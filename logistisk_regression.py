"""
Särdrag:

Katigorisera ord mha POS-tagger, bygga egen eller köra existerande bibliotek

Kodning av senaste (icke-namn) substantivet:
- Ändelse
    prev_noun_suf1 = "en" (boken, bilen) ger stark signal för den.
    prev_noun_suf2 = "et" (huset, bordet) ger stark signal för det.
    prev_noun_suf3 = "rna" (hundarna, bilarna) ger stark signal för de/dem.
- Random indexing vektorn för senaste substantivet
    Varje dimension är ett eget särdrag, 100-200 dimensioner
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
from collections import defaultdict
from collections import Counter


class PersonalPronounLogisticRegression:
    """
    Klassen bygger upp särdragen och tränar modellen.
    """

    def __init__(self, txt_files):

        # Parametrar
        self.N_MOST_COMMON_WORDS = 2000
        self.LR_WORD_OFFSETS = (-2, -1, 1, 2)
        self.MINIBATCH_SIZE = 100
        self.CONVERGENCE_MARGIN = 0.01
        self.LEARNING_RATE = 0.1

        # Random Indexing
        self.RI_DIMENSIONS = 200
        self.RI_NON_ZERO = 10
        self.non_zero_values = (-1, 1)
        self.rv = None
        self.cv = None

        # Global (alla tokens)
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

        # N vanligaste orden i träningsdatan
        self.most_common_words = None
        self.most_common2id = None
        self.V_most_common = None

        # Tokenizera och hitta vanligaste ord
        self._process_files(txt_files)

        # Bygga RI-vektorer
        self._create_word_vectors()

        # Bygga self.x och self.y för minibatch
        self._build_features_and_labels()

        self.DATAPOINTS = sum(len(book_pos) for book_pos in self.pronoun_positions)

        # Viktmatrisen
        self.theta = np.zeros((16, self.x.shape[1]), dtype=np.float32)

    def compute_loss(self, x_batch, y_batch):
        probs = self.softmax(x_batch)
        m = len(y_batch)

        # Plocka ut sannolikheten modellen gav till det rätta pronomenet på varje rad
        correct_probs = probs[np.arange(m), y_batch]

        # Lägg till 1e-12 så att log(0) aldrig ger -inf eller NaN
        return -np.mean(np.log(correct_probs + 1e-12))

    def softmax(self, x_batch):
        # (m, D) @ (D, 16) -> (m, 16)
        z = x_batch @ self.theta.T
        # Subtrahera radens maxvärde för att undvika overflow i np.exp()
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def compute_gradient_minibatch(self, minibatch):
        x_batch, y_batch = minibatch
        m = len(y_batch)

        # 1. Räkna ut sannolikheter för alla 16 pronomen, form (m, 16)
        probs = self.softmax(x_batch)

        # 2. Felet (P - Y): dra bort 1 på kolumnen för det rätta pronomenet på varje rad
        # (samma sak som att skapa en one-hot-matris Y, men utan extra minne)
        error = probs
        error[np.arange(m), y_batch] -= 1.0

        # 3. Gradient för hela viktmatrisen: (D, m) @ (m, 16) -> (D, 16) -> transponera till (16, D)
        grad = (x_batch.T @ error).T / m
        return grad

    def minibatch_fit(self):
        """
        Performs Mini-batch Gradient Descent.
        """
        # self.init_plot(self.FEATURES)

        # YOUR CODE HERE

        for i in range(100000):

            indices = np.random.randint(0, self.DATAPOINTS, size=self.MINIBATCH_SIZE)

            minibatch = (self.x[indices], self.y[indices])

            self.gradient = self.compute_gradient_minibatch(minibatch)

            if np.sum(self.gradient**2) < self.CONVERGENCE_MARGIN:
                print("Convergence reached")
                break

            if i % 500 == 0:
                loss = self.compute_loss(self.x, self.y)
                print(loss)

            self.theta = self.theta - self.LEARNING_RATE * self.gradient

    def _process_files(self, txt_files):
        """
        Fyller self.books med tokens-listor\n
        Varje token består av ORDET, POS, MORFOLOGI, Distans till senaste namn, distans till senaste substantiv
        """
        # ladda in svenska tokenizering och POS-taggingen från spaCy
        nlp = spacy.load("sv_core_news_md", disable=["parser", "ner", "lemmatizer"])

        self.books = []

        self.pronoun_positions = []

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

            self.books.append(tokens)
            self.pronoun_positions.append(book_pronouns)

            print(f"Läst in {len(tokens)} tokens")

        # Hitta de N vanligate orden
        self.most_common_words = [
            word for word, _ in self.word_count.most_common(self.N_MOST_COMMON_WORDS)
        ] + ["UNK", "PAD", "<gap>"]
        self.most_common2id = {word: i for i, word in enumerate(self.most_common_words)}
        self.V_most_common = len(self.most_common_words)

        for i in range(10):
            print(self.most_common_words[i])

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

        for tokens in self.books:
            for i, (word, *_) in enumerate(tokens):
                focus_id = self.word2id[word.lower()]
                for j in self.LR_WORD_OFFSETS:
                    if 0 <= i + j < len(tokens):
                        neighbor_id = self.word2id[tokens[i + j][0].lower()]
                        self.cv[focus_id] += np.roll(self.rv[neighbor_id], shift=j)

        norms = np.linalg.norm(self.cv, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.cv = self.cv / norms

    def build_weight_matrix(self):
        pass
        # self._construct_one_hot_word_matrix()

    def _build_features_and_labels(self):
        offsets = self.LR_WORD_OFFSETS  # t.ex. (-2, -1, 1, 2)
        n_slots = len(offsets)

        # Topp-orden + UNK + PAD per grannposition
        unk_id = self.most_common2id["UNK"]
        pad_id = self.most_common2id["PAD"]
        gap_id = self.most_common2id["<gap>"]
        vocab_size = self.V_most_common
        onehot_cols = n_slots * vocab_size

        bias_col = 0
        onehot_start = 1
        onehot_cols = n_slots * vocab_size
        ri_start = onehot_start + onehot_cols
        ri_dim = self.cv.shape[1]
        total_cols = ri_start + ri_dim

        rows = []
        cols = []
        vals = []
        labels = []

        row_idx = 0

        for tokens, gap_indices in zip(self.books, self.pronoun_positions):
            n_tokens = len(tokens)
            gap_set = set(gap_indices)

            for gap_idx in gap_indices:
                word, _, _, _, dist_noun = tokens[gap_idx]
                labels.append(self.pronoun2id[word.lower()])

                # 0. Dummy-variabeln: alltid 1.0 på varje rad
                rows.append(row_idx)
                cols.append(bias_col)
                vals.append(1.0)

                # 1. One-hot-särdrag för grannorden runt pronomenluckan
                for slot, offset in enumerate(offsets):
                    pos = gap_idx + offset
                    if not (0 <= pos < n_tokens):
                        w_idx = pad_id
                    elif pos in gap_set:
                        w_idx = gap_id
                    else:
                        neighbor_lower = tokens[pos][0].lower()
                        w_idx = self.most_common2id.get(neighbor_lower, unk_id)

                    col_idx = slot * vocab_size + w_idx
                    rows.append(row_idx)
                    cols.append(col_idx)
                    vals.append(1.0)

                # 2. RI-vektor för senaste substantiv, viktad med 1 / dist_noun
                if dist_noun is not None and dist_noun > 0:
                    noun_pos = gap_idx - dist_noun
                    noun_lower = tokens[noun_pos][0].lower()
                    ri_word_id = self.word2id.get(noun_lower)

                    if ri_word_id is not None:
                        weight = 1.0 / (1 + 0.1 * dist_noun)
                        ri_vec = self.cv[ri_word_id] * weight

                        # Lägg bara till icke-nollor så matrisen förblir gles
                        nonzero_dims = np.flatnonzero(ri_vec)
                        if nonzero_dims.size > 0:
                            rows.extend([row_idx] * nonzero_dims.size)
                            cols.extend((onehot_cols + nonzero_dims).tolist())
                            vals.extend(ri_vec[nonzero_dims].tolist())

                row_idx += 1

        self.x = csr_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)),
            shape=(row_idx, total_cols),
            dtype=np.float32,
        )
        self.y = np.asarray(labels, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(
        description="Bearbeta textfiler för pronomenuppgiften."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Mapp som innehåller .txt-filerna (standard: data)",
    )
    args = parser.parse_args()

    txt_files = sorted(args.data_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"Hittade inga .txt-filer i {args.data_dir.resolve()}")

    lr = PersonalPronounLogisticRegression(txt_files)
    lr.minibatch_fit()


if __name__ == "__main__":
    main()
