"""
Särdrag:

Katigorisera ord mha POS-tagger, bygga egen eller köra existerande bibliotek

Kodning av senaste (icke-namn) substantivet:
- Ändelse
    prev_noun_suf1 = "en" (boken, bilen) ger stark signal för den.
    prev_noun_suf2 = "et" (huset, bordet) ger stark signal för det.
    prev_noun_suf3 = "rna" (hundarna, bilarna) ger stark signal för de/dem.
- Random indexing vektorn för senaste substantivet
    Varje dimension är ett eget särdrag, 200 dimensioner
- Skala alla ovan med avstånd till substantivet
    Prev_noun_dist = 1 / (1 + 0.1 * d)

Kodning av senaste namn:
- Vanlig namnlista från typ SCB, skapa binärdrag med distans-vikt
    prev_propn_is_male 1 / (1 + 0.1 * d) eller 0
    prev_propn_is_female 1 / (1 + 0.1 * d) eller 0
    prev_propn_other 1 / (1 + 0.1 * d) eller 0

Kodning av senaste pronomen:
- Ett särdrag för varje senaste möjliga pronomen och grupperat särdrag för person/genus
    Avtagande vikt beroende på hur långt från ordet det senaste pronomet är:
    prev_pron_honom = 1 / (1 + 0.1 * d) eller 0 (enskilt)
    prev_pron_group_HAN = 1 / (1 + 0.1 * d) eller 0 (grupp)
    Crossed_quote = OM TRUE, halvera vikterna ovan (finns bindesträck, talstreck eller citat-tecken mellan senaste pronomen eller ej)

Kodning av två senaste ord och två ord som följer (viktigt!!!):
    Sätta alla personliga pronomen till "<gap>" i träningen för att det kommer vara luckor i praktiken
- One-hot särdrag för varje ord av de 2000 vanligaste orden, ett för varje av de 4 positionerna
- One-hot särdrag för ordklass av de fyra rundomkringliggande orden, (ordklass fås av POS-tagger)

Dra igenom allt genom ett Softmax-lager för att hitta det pronomen som har högst sannolikhet!
"""

import numpy as np
from scipy.sparse import csr_matrix
import spacy
from pathlib import Path
import argparse
from collections import Counter
import pickle


class PersonalPronounNeuralNetwork:
    """
    Klassen bygger upp särdragen och tränar modellen.
    """

    def __init__(self, txt_files=None):

        # Parametrar
        self.N_MOST_COMMON_WORDS = 2000
        self.LR_WORD_OFFSETS = (-2, -1, 1, 2)
        self.MINIBATCH_SIZE = 100
        self.CONVERGENCE_MARGIN = 0.01
        self.LEARNING_RATE = 0.05

        # Random Indexing
        self.RI_DIMENSIONS = 50
        self.RI_NON_ZERO = 5
        self.non_zero_values = (-1, 1)
        self.rv = None
        self.cv = None

        # Global (alla unika tokens)
        self.id2word = []
        self.word2id = {}
        self.word_count = Counter()

        # Personliga pronomen
        self.PERSONAL_PRONOUNS = [
            "jag",
            "mig",
            "du",
            "dig",
            "han",
            "honom",
            "hon",
            "henne",
            "den",
            "det",
            "vi",
            "oss",
            "ni",
            "er",
            "de",
            "dem",
        ]
        self.N_PRONOUNS = len(self.PERSONAL_PRONOUNS)
        self.pronoun2id = {p: i for i, p in enumerate(self.PERSONAL_PRONOUNS)}

        # Ändelser av substantiv

        self.NOUN_SUFFIX_GROUPS = [
            ("en", "n"),  # (den)
            ("et", "t"),  # (det)
            ("rna", "na"),  # (de/dem)
            ("ar", "er", "or"),  # (de/dem)
        ]
        self.N_NOUN_SUFFIXES = len(self.NOUN_SUFFIX_GROUPS)

        # Namnlistor (SCB)
        self.N_PROPN_FEATURES = 3  # [male, female, other]
        self.male_names = self._load_name_list("namn/mansnamn.csv")
        self.female_names = self._load_name_list("namn/kvinnonamn.csv")

        # POS taggar från spaCy biblioteket
        self.POS_TAGS = [
            "ADJ",
            "ADP",
            "ADV",
            "AUX",
            "CCONJ",
            "DET",
            "INTJ",
            "NOUN",
            "NUM",
            "PART",
            "PRON",
            "PROPN",
            "PUNCT",
            "SCONJ",
            "SYM",
            "VERB",
            "X",
            "PAD",
            "<gap>",
        ]
        self.pos2id = {pos: i for i, pos in enumerate(self.POS_TAGS)}
        self.N_POS = len(self.POS_TAGS)

        # N vanligaste orden i träningsdatan
        self.most_common_words = None
        self.most_common2id = None
        self.V_most_common = None

        if txt_files is not None:
            self.books, self.pronoun_positions = self._process_files(
                txt_files, is_training=True
            )
            self._create_word_vectors()
            self.x, self.y = self._build_features_and_labels(
                self.books, self.pronoun_positions
            )
            self.DATAPOINTS = self.x.shape[0]
            # Vikter
            D = self.x.shape[1]
            H = 128  # Antal dolda neuroner (testa 64, 128 eller 256)

            self.W1 = (np.random.randn(D, H) * np.sqrt(2.0 / D)).astype(np.float32)
            self.b1 = np.zeros((1, H), dtype=np.float32)

            self.W2 = (np.random.randn(H, self.N_PRONOUNS) * np.sqrt(2.0 / H)).astype(
                np.float32
            )
            self.b2 = np.zeros((1, self.N_PRONOUNS), dtype=np.float32)

    def save_model(self, filepath="modell_nn.pkl"):
        model_data = {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "cv": self.cv,
            "word2id": self.word2id,
            "most_common_words": self.most_common_words,
            "most_common2id": self.most_common2id,
            "V_most_common": self.V_most_common,
            "PERSONAL_PRONOUNS": self.PERSONAL_PRONOUNS,
            "pronoun2id": self.pronoun2id,
            "LR_WORD_OFFSETS": self.LR_WORD_OFFSETS,
        }
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)
        print(f"Modell sparad till {filepath}")

    def load_model(self, filepath="modell_nn.pkl"):
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)
        for key, value in model_data.items():
            setattr(self, key, value)
        print(f"Modell laddad från {filepath}")

    def demo(self):
        nlp = spacy.load("sv_core_news_md", disable=["parser", "ner", "lemmatizer"])
        print("\n=== Pronomen-demo ===")
        print(
            "Skriv en mening med * där pronomen saknas (t.ex. 'När Kajsa åt middag kom * hem')."
        )
        print("Skriv 'q' eller tryck Ctrl+C för att avsluta.\n")

        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nAvslutar demo.")
                break

            if not text or text.lower() in {"q", "quit", "exit"}:
                print("Avslutar demo.")
                break

            doc = nlp(text)
            tokens = []
            gap_indices = []
            last_propn_idx = None
            last_noun_idx = None

            for token in doc:
                if token.is_space:
                    continue

                curr_idx = len(tokens)
                dist_propn = (
                    curr_idx - last_propn_idx if last_propn_idx is not None else None
                )
                dist_noun = (
                    curr_idx - last_noun_idx if last_noun_idx is not None else None
                )

                tokens.append(
                    (token.text, token.pos_, str(token.morph), dist_propn, dist_noun)
                )

                if token.text == "*":
                    gap_indices.append(curr_idx)
                elif token.pos_ == "PROPN":
                    last_propn_idx = curr_idx
                elif token.pos_ == "NOUN":
                    last_noun_idx = curr_idx

            if not gap_indices:
                print("Hittade inga luckor (*). Försök igen.\n")
                continue

            gap_set = set(gap_indices)
            prev_probs = None
            prev_pron_idx = None
            filled_words = [t[0] for t in tokens]

            for nr, gap_idx in enumerate(gap_indices, start=1):
                prev_dist = (
                    (gap_idx - prev_pron_idx) if prev_pron_idx is not None else None
                )
                c, v = self._extract_gap_features(
                    tokens, gap_idx, gap_set, prev_probs, prev_dist
                )

                v_arr = np.asarray(v, dtype=np.float32)
                z1 = v_arr @ self.W1[c, :] + self.b1[0]
                h1 = np.maximum(0.0, z1)
                z2 = h1 @ self.W2 + self.b2[0]

                z2 -= np.max(z2)
                probs = np.exp(z2)
                probs /= np.sum(probs)

                # Plocka ut topp 3 för att se både vinnaren och runner-ups
                top3 = np.argsort(probs)[-3:][::-1]
                best_pron = self.PERSONAL_PRONOUNS[top3[0]]
                best_pct = probs[top3[0]] * 100
                runner_ups = ", ".join(
                    f"{self.PERSONAL_PRONOUNS[i]} {probs[i] * 100:.1f}%"
                    for i in top3[1:]
                )

                print(
                    f"Lucka {nr}: {best_pron} ({best_pct:.1f}% sannolikhet)  [{runner_ups}]"
                )
                filled_words[gap_idx] = f"[{best_pron}]"

                prev_probs = probs
                prev_pron_idx = gap_idx

            print(f"Förslag: {' '.join(filled_words)}\n")

    def _evaluate_books(self, test_books, test_pronouns, print_dist=False):
        correct = 0
        total = 0
        loss_sum = 0.0
        true_counts = np.zeros(self.N_PRONOUNS, dtype=int)

        for tokens, gap_indices in zip(test_books, test_pronouns):
            gap_set = set(gap_indices)
            prev_probs = None
            prev_pron_idx = None

            for gap_idx in gap_indices:
                true_id = self.pronoun2id[tokens[gap_idx][0].lower()]
                true_counts[true_id] += 1

                prev_dist = (
                    (gap_idx - prev_pron_idx) if prev_pron_idx is not None else None
                )

                c, v = self._extract_gap_features(
                    tokens, gap_idx, gap_set, prev_probs, prev_dist
                )

                v_arr = np.asarray(v, dtype=np.float32)
                z1 = v_arr @ self.W1[c, :] + self.b1[0]
                h1 = np.maximum(0.0, z1)
                z2 = h1 @ self.W2 + self.b2[0]

                z2 -= np.max(z2)
                probs = np.exp(z2)
                probs /= np.sum(probs)
                pred_id = int(np.argmax(probs))
                loss_sum += -np.log(probs[true_id] + 1e-12)
                correct += int(pred_id == true_id)
                total += 1

                prev_probs = probs
                prev_pron_idx = gap_idx

        test_loss = loss_sum / total
        accuracy = (correct / total) * 100
        print(
            f"Test loss: {test_loss:.4f} | Test accuracy: {accuracy:.2f}% ({correct}/{total} rätt)"
        )

        if print_dist:
            print("\nFaktisk fördelning av pronomen i testkorpus:")
            # Sortera från vanligast till ovanligast
            for p_id in np.argsort(true_counts)[::-1]:
                pron = self.PERSONAL_PRONOUNS[p_id]
                count = true_counts[p_id]
                pct = (count / total) * 100
                print(f"  {pron:<6}: {count:>5} ({pct:5.2f}%)")
            print()

        return test_loss, accuracy

    def evaluate(self, test_files):
        test_books, test_pronouns = self._process_files(test_files, is_training=False)
        return self._evaluate_books(test_books, test_pronouns, print_dist=True)

    def _softmax_logits(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, x_batch):
        z1 = x_batch @ self.W1 + self.b1  # (m, D) @ (D, H) -> (m, H)
        h1 = np.maximum(0.0, z1)  # ReLU
        z2 = h1 @ self.W2 + self.b2  # (m, H) @ (H, 16) -> (m, 16)
        probs = self._softmax_logits(z2)
        return z1, h1, probs

    def compute_gradients_mlp(self, x_batch, y_batch, weight_decay=1e-4):
        m = len(y_batch)
        z1, h1, probs = self.forward(x_batch)

        # 1. Fel i utlagret (P - Y) / m
        dz2 = probs
        dz2[np.arange(m), y_batch] -= 1.0
        dz2 /= m

        # 2. Gradienter för lager 2
        dW2 = h1.T @ dz2 + weight_decay * self.W2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # 3. Skicka felet bakåt genom lager 2 och ReLU
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (z1 > 0)  # ReLU-derivatan: 1 om z1 > 0, annars 0

        # 4. Gradienter för lager 1
        dW1 = (x_batch.T @ dz1) + weight_decay * self.W1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return dW1, db1, dW2, db2

    def compute_loss(self, x_batch, y_batch):
        _, _, probs = self.forward(x_batch)
        m = len(y_batch)
        correct_probs = probs[np.arange(m), y_batch]
        return -np.mean(np.log(correct_probs + 1e-12))

    def minibatch_fit(self, iterations=20000):
        """
        Performs Mini-batch Gradient Descent.
        """
        for i in range(iterations):

            indices = np.random.randint(0, self.DATAPOINTS, size=self.MINIBATCH_SIZE)

            minibatch = (self.x[indices], self.y[indices])

            dW1, db1, dW2, db2 = self.compute_gradients_mlp(minibatch[0], minibatch[1])
            self.W1 -= self.LEARNING_RATE * dW1
            self.b1 -= self.LEARNING_RATE * db1
            self.W2 -= self.LEARNING_RATE * dW2
            self.b2 -= self.LEARNING_RATE * db2

            if i % 500 == 0:
                loss = self.compute_loss(self.x, self.y)
                print(f"Cross entropy loss: {loss:.3f}, iteration {i}")

    def _process_files(self, txt_files, is_training=True):
        """
        Fyller self.books med tokens-listor\n
        Varje token består av ORDET, POS, MORFOLOGI, Distans till senaste namn, distans till senaste substantiv
        """
        # ladda in svenska tokenizering och POS-taggingen från spaCy
        nlp = spacy.load("sv_core_news_md", disable=["parser", "ner", "lemmatizer"])

        books = (
            []
        )  # lista där varje index är lista med tokens och dess info från en bok
        pronoun_positions = []  # positionerna som antingen tränas på eller gissas på

        # Processa txt filer i data-mappen
        for file_path in txt_files:
            text = file_path.read_text(encoding="utf-8")
            stycken = [s for s in text.split("\n\n") if s.strip()]

            tokens = []
            book_pronouns = []
            last_propn_idx = None
            last_noun_idx = None

            for doc in nlp.pipe(stycken):
                for token in doc:
                    if not token.is_space:
                        w = token.lower_
                        if is_training:
                            if w not in self.word2id:
                                self.word2id[w] = len(self.id2word)
                                self.id2word.append(w)
                            self.word_count[w] += 1

                        curr_idx = len(tokens)
                        dist_propn = (
                            curr_idx - last_propn_idx
                            if last_propn_idx is not None
                            else None
                        )
                        dist_noun = (
                            curr_idx - last_noun_idx
                            if last_noun_idx is not None
                            else None
                        )

                        tokens.append(
                            (
                                token.text,
                                token.pos_,
                                str(token.morph),
                                dist_propn,
                                dist_noun,
                            )
                        )

                        if token.pos_ == "PROPN":
                            last_propn_idx = curr_idx
                        elif token.pos_ == "NOUN":
                            last_noun_idx = curr_idx

                        if (
                            w in self.PERSONAL_PRONOUNS
                            and token.pos_ == "PRON"
                            and "Poss=Yes" not in str(token.morph)
                        ):
                            book_pronouns.append(curr_idx)

            books.append(tokens)
            pronoun_positions.append(book_pronouns)

            print(f"Läst in {len(tokens)} tokens från {file_path.name}")

        # Hitta de N vanligate orden om modellen tränar
        if is_training:
            self.most_common_words = [
                word
                for word, _ in self.word_count.most_common(self.N_MOST_COMMON_WORDS)
            ] + ["UNK", "PAD", "<gap>"]
            self.most_common2id = {
                word: i for i, word in enumerate(self.most_common_words)
            }
            self.V_most_common = len(self.most_common_words)

        return books, pronoun_positions

    def _create_word_vectors(self):
        """
        Denna funktion skapar random vektorer och konstanta vektorer till alla ord i träningsdatan.
        """

        self.rv = np.zeros((len(self.id2word), self.RI_DIMENSIONS), dtype=int)
        self.cv = np.zeros((len(self.id2word), self.RI_DIMENSIONS), dtype=float)

        for k in range(len(self.id2word)):
            rv = np.zeros(self.RI_DIMENSIONS, dtype=int)
            indicies = np.random.choice(rv.size, self.RI_NON_ZERO, replace=False)
            rv[indicies] += np.random.choice(
                self.non_zero_values, size=self.RI_NON_ZERO
            )

            self.rv[k] = rv
        # Vikt per ord baserat på hur ofta det förekommer: 1 / sqrt(count)
        word_weights = np.array(
            [1.0 / np.sqrt(max(1, self.word_count[w])) for w in self.word2id],
            dtype=float,
        )
        for tokens in self.books:
            for i, (word, *_) in enumerate(tokens):
                focus_id = self.word2id[word.lower()]
                for j in self.LR_WORD_OFFSETS:
                    if 0 <= i + j < len(tokens):
                        neighbor_id = self.word2id[tokens[i + j][0].lower()]
                        weight = word_weights[neighbor_id]
                        self.cv[focus_id] += weight * np.roll(
                            self.rv[neighbor_id], shift=j
                        )

        norms = np.linalg.norm(self.cv, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.cv = self.cv / norms

    def _load_name_list(self, filepath):
        path = Path(filepath)
        if not path.exists():
            print(f"Varning: Hittade inte namnlistan {filepath}")
            return set()
        return {
            line.strip().lower()
            for line in path.read_text(encoding="utf-8").splitlines()
            if len(line.strip()) > 1
        }

    def _total_features(self):
        """
        Returnerar totala antalet features
        """
        return (
            1
            + len(self.LR_WORD_OFFSETS) * self.V_most_common
            + len(self.LR_WORD_OFFSETS) * self.N_POS
            + self.cv.shape[1]
            + self.N_PRONOUNS
            + self.N_NOUN_SUFFIXES
            + self.N_PROPN_FEATURES
        )

    def _extract_gap_features(
        self, tokens, gap_idx, gap_set, prev_pron_id, prev_pron_dist
    ):
        offsets = self.LR_WORD_OFFSETS
        n_tokens = len(tokens)
        vocab_size = self.V_most_common

        unk_id = self.most_common2id["UNK"]
        pad_id = self.most_common2id["PAD"]
        gap_id = self.most_common2id["<gap>"]

        # Kolumnlayout: [0: bias] [1..onehot] [..RI] [..prev_pron (16 st)]
        bias_col = 0
        onehot_start = 1
        pos_start = onehot_start + len(offsets) * vocab_size
        ri_start = pos_start + len(offsets) * self.N_POS
        noun_suf_start = ri_start + self.cv.shape[1]
        propn_start = noun_suf_start + self.N_NOUN_SUFFIXES
        prev_pron_start = propn_start + self.N_PROPN_FEATURES

        cols = [bias_col]
        vals = [1.0]

        # 1. One-hot och POS för grannord
        pos_pad_id = self.pos2id["PAD"]
        pos_gap_id = self.pos2id["<gap>"]
        pos_x_id = self.pos2id["X"]
        for slot, offset in enumerate(offsets):

            position = gap_idx + offset
            if not (0 <= position < n_tokens):
                w_idx = pad_id
                p_idx = pos_pad_id
            elif position in gap_set:
                w_idx = gap_id
                p_idx = pos_gap_id
            else:
                w_idx = self.most_common2id.get(tokens[position][0].lower(), unk_id)
                p_idx = self.pos2id.get(tokens[position][1], pos_x_id)

            # One-hot för grannord
            cols.append(onehot_start + slot * vocab_size + w_idx)
            vals.append(1.0)

            # One-hot för grannordets POS-tagg
            cols.append(pos_start + slot * self.N_POS + p_idx)
            vals.append(1.0)

        # 2. RI-vektor för senaste substantiv
        dist_noun = tokens[gap_idx][4]
        if dist_noun is not None and dist_noun > 0:
            noun_lower = tokens[gap_idx - dist_noun][0].lower()
            ri_word_id = self.word2id.get(noun_lower)
            weight = 1.0 / (1.0 + 0.1 * dist_noun)
            if ri_word_id is not None:
                ri_vec = self.cv[ri_word_id] * weight
                nonzero_dims = np.flatnonzero(ri_vec)
                if nonzero_dims.size > 0:
                    cols.extend((ri_start + nonzero_dims).tolist())
                    vals.extend(ri_vec[nonzero_dims].tolist())

            # Eventuellt kapa bort s i slutet av substantiv om det är i genetiv
            noun_stem = (
                noun_lower[:-1]
                if noun_lower.endswith("s") and len(noun_lower) > 3
                else noun_lower
            )
            # Kolla vilket suffix substantivet har och lägga till som vikt
            for suf_idx, suffixes in enumerate(self.NOUN_SUFFIX_GROUPS):
                if noun_stem.endswith(suffixes):
                    cols.append(noun_suf_start + suf_idx)
                    vals.append(weight)

        # 3. Ta reda på om senaste egennamn är man eller kvinna
        dist_propn = tokens[gap_idx][3]
        if dist_propn is not None and dist_propn > 0:
            propn_lower = tokens[gap_idx - dist_propn][0].lower()
            weight = 1.0 / (1.0 + 0.1 * dist_propn)

            # Hantera dubbelnamn och genitiv-s
            base_name = propn_lower.split("-")[0]
            candidates = [base_name]
            if base_name.endswith("s") and len(base_name) > 2:
                candidates.append(base_name[:-1])

            if any(name in self.male_names for name in candidates):
                cols.append(propn_start + 0)  # prev_propn_is_male
            elif any(name in self.female_names for name in candidates):
                cols.append(propn_start + 1)  # prev_propn_is_female
            else:
                cols.append(propn_start + 2)  # prev_propn_other
            vals.append(weight)

        # 4. Senaste pronomen (enskilt, avståndsviktat)
        if prev_pron_id is not None and prev_pron_dist is not None:
            weight = 1.0 / (1.0 + 0.1 * prev_pron_dist)
            if isinstance(prev_pron_id, (int, np.integer)):
                cols.append(prev_pron_start + prev_pron_id)
                vals.append(weight)
            else:
                # Alla sannolikheter för vad tidigare pronomen var
                cols.extend(range(prev_pron_start, prev_pron_start + self.N_PRONOUNS))
                vals.extend((prev_pron_id * weight).tolist())

        return cols, vals

    def _build_features_and_labels(self, books, pronoun_positions):
        rows, cols, vals, labels = [], [], [], []
        row_idx = 0

        for tokens, gap_indices in zip(books, pronoun_positions):
            gap_set = set(gap_indices)
            prev_pron_id = None
            prev_pron_idx = None

            # loopa igenom varje lucka
            for gap_idx in gap_indices:
                # identifiera sanna värdet i nuvarande lucka
                true_id = self.pronoun2id[tokens[gap_idx][0].lower()]
                # lägga till facit till labels-listan
                labels.append(true_id)

                # distans till föregående pronomen
                prev_dist = (
                    (gap_idx - prev_pron_idx) if prev_pron_idx is not None else None
                )

                # ta reda på särdragen för en position
                c, v = self._extract_gap_features(
                    tokens, gap_idx, gap_set, prev_pron_id, prev_dist
                )

                # lägger till så många rader som icke-nollor av särdragen för nuvarande position
                rows.extend([row_idx] * len(c))
                # förlänga columner och värdena i varje
                cols.extend(c)
                vals.extend(v)
                row_idx += 1

                # uppdatera med facit inför nästa lucka
                prev_pron_id = true_id
                prev_pron_idx = gap_idx

        # bygga spare-matrisen
        x = csr_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)),
            shape=(row_idx, self._total_features()),
            dtype=np.float32,
        )
        # facit
        y = np.asarray(labels, dtype=np.int64)
        return x, y

    """
    sjukt AI genererad kod nedan för att se vilka features som väger tyngst
    """

    def ablate_blocks(self, test_files):
        test_books, test_pronouns = self._process_files(test_files, is_training=False)

        n_offsets = len(self.LR_WORD_OFFSETS)
        w_start = 1
        pos_start = w_start + n_offsets * self.V_most_common
        ri_start = pos_start + n_offsets * self.N_POS
        suf_start = ri_start + self.cv.shape[1]
        propn_start = suf_start + self.N_NOUN_SUFFIXES
        prev_start = propn_start + self.N_PROPN_FEATURES
        end = self.W1.shape[0]

        blocks = {
            "Grannord": (w_start, pos_start),
            "POS-taggar": (pos_start, ri_start),
            "RI-vektor": (ri_start, suf_start),
            "Substantivändelser": (suf_start, propn_start),
            "Egennamn (SCB)": (propn_start, prev_start),
            "Senaste pronomen": (prev_start, end),
        }

        original_W1 = self.W1.copy()
        print("=== Baslinje (alla särdrag) ===")
        base_loss, base_acc = self._evaluate_books(test_books, test_pronouns, print_dist=True)

        for name, (start, stop) in blocks.items():
            if start == stop:
                continue
            self.W1 = original_W1.copy()
            self.W1[start:stop, :] = 0.0
            print(f"\n=== Utan {name} ===")
            loss, acc = self._evaluate_books(test_books, test_pronouns)
            print(
                f"  Effekt: loss {loss - base_loss:+.4f}, accuracy {acc - base_acc:+.2f} %-enheter"
            )

        self.W1 = original_W1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--test-dir", type=Path, default=Path("test_data"))
    parser.add_argument("--model", type=Path, default=Path("modell_nn.pkl"))
    parser.add_argument(
        "--iterations",
        type=int,
        default=100000,
        help="Antal iterationer som träningen pågår i (default = 100 000)",
    )
    parser.add_argument(
        "--load",
        action="store_true",
        help="Ladda sparad modell i stället för att träna",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Starta interaktivt demo i terminalen",
    )
    args = parser.parse_args()

    if args.demo:
        lr = PersonalPronounNeuralNetwork()
        lr.load_model(args.model)
        lr.demo()
        return

    if args.load:
        lr = PersonalPronounNeuralNetwork()
        lr.load_model(args.model)
    else:
        txt_files = sorted(args.data_dir.glob("*.txt"))
        lr = PersonalPronounNeuralNetwork(txt_files)
        lr.minibatch_fit(iterations=args.iterations)
        lr.save_model(args.model)

    test_files = sorted(args.test_dir.glob("*.txt"))
    if test_files:
        lr.ablate_blocks(test_files)


if __name__ == "__main__":
    main()
