import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================================================
# TinyGPT-IT Stories
# Purpose: deliberately overfit 10 Italian stories, so that the
# first few words of a story reproduce the whole story.
# ============================================================

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

D_MODEL = 128
N_HEAD = 4
N_LAYER = 2
D_FF = 512
BLOCK_SIZE = 1024          # must hold one whole story (characters + BOS)

BATCH_SIZE = 5
MAX_EPOCHS = 3000
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
TARGET_LOSS = 0.01         # keep training a bit past "just memorized"
CHECK_EVERY = 25

CHECKPOINT = Path("tinygpt_it_stories.pt")

# Every story starts with a different letter, so even the first word
# identifies it without ambiguity. Keep this property if you edit them.
STORIES = [
    """c'era giovane pescatore che viveva in un piccolo paese sul mare.
    ogni mattina usciva con la sua barca prima del sorgere del sole. un giorno
    trovò nella rete una bottiglia verde con dentro un foglio. sul foglio c'era
    la mappa di un'isola lontana. marco partì con il suo cane e remò per tre
    giorni. sull'isola non trovò oro, ma un vecchio faro abbandonato. salì le
    scale, accese la lampada e quella notte salvò una nave che si era persa
    nella tempesta. il capitano lo ringraziò con le lacrime agli occhi. da
    allora marco diventò il guardiano del faro e non si sentì mai più inutile.""",

    """nella grande biblioteca della città viveva un topo di nome arturo. di
    giorno dormiva dietro i dizionari e di notte leggeva alla luce della luna.
    conosceva i poeti, gli scienziati e tutte le ricette del mondo. una sera
    una bambina di nome elena rimase chiusa dentro per errore. aveva paura del
    buio e cominciò a piangere. arturo spinse giù dallo scaffale un libro di
    fiabe, che cadde aperto ai suoi piedi. elena lesse ad alta voce finché la
    paura sparì. la mattina dopo i genitori la trovarono addormentata, con una
    briciola di formaggio accanto alla mano.""",

    """il signor bruno faceva l'orologiaio da quarant'anni in una bottega
    stretta e silenziosa. un pomeriggio entrò una donna con un orologio d'oro
    che si era fermato alle cinque. disse che apparteneva a suo padre e che non
    camminava dal giorno della sua partenza. bruno lo aprì con pazienza e
    trovò, nascosto sotto il meccanismo, un biglietto sottile. c'era scritto
    che il tempo perduto non torna, ma l'affetto rimane. la donna lesse quelle
    parole due volte. poi chiese a bruno di far ripartire le lancette, perché
    era pronta a ricominciare a vivere.""",

    """una piccola nuvola di nome nina non sapeva ancora fare la pioggia. le
    sorelle più grandi bagnavano i campi, riempivano i laghi e disegnavano
    arcobaleni. nina invece riusciva solo a fare ombra. un'estate molto calda
    vide un contadino seduto in mezzo alla terra secca. si fermò sopra di lui
    per proteggerlo dal sole e rimase lì tutto il giorno. l'uomo sorrise e le
    disse grazie. nina si commosse così tanto che dai suoi occhi caddero mille
    gocce. il grano tornò verde e la piccola nuvola capì che la gentilezza
    viene prima della forza.""",

    """sofia voleva costruire una macchina capace di volare. aveva dodici anni,
    una cassetta di attrezzi e un quaderno pieno di disegni. il primo tentativo
    finì nel pollaio e il secondo nella fontana della piazza. i vicini ridevano,
    ma la nonna le preparava il tè e le chiedeva che cosa avesse imparato. sofia
    scriveva ogni errore sul quaderno e ricominciava. dopo un anno di lavoro il
    suo aliante di legno e tela si alzò sopra i tetti per un minuto intero.
    quando atterrò, tutto il paese applaudiva. la nonna invece le chiese
    semplicemente quale sarebbe stato il prossimo progetto.""",

    """quando il vecchio mulino smise di girare, gli abitanti della valle
    pensarono che il fiume fosse morto. solo il piccolo davide decise di salire
    fino alla sorgente. camminò tra i castagni, attraversò un ponte di pietra e
    incontrò una volpe con la coda bianca. la volpe lo guidò fino a una frana
    che bloccava l'acqua. davide non poteva spostare i massi da solo, così
    corse a chiamare tutto il villaggio. lavorarono insieme per due giorni.
    alla fine il fiume scese cantando, il mulino riprese a girare e il pane
    tornò a profumare in ogni casa.""",

    """ogni domenica la signora rosa apparecchiava la tavola per due, anche se
    viveva sola da molto tempo. un inverno bussò alla porta uno studente
    straniero che aveva perso l'ultimo treno. parlava poco italiano e tremava
    per il freddo. rosa gli diede una coperta, un piatto di minestra e il posto
    che era rimasto vuoto. il ragazzo tornò la domenica seguente con del pane,
    poi con un amico, poi con una chitarra. in primavera la cucina era piena di
    voci e rosa dovette comprare altre sei sedie. non aveva mai speso dei soldi
    con tanta gioia.""",

    """dopo la grande nevicata il robot giardiniere si svegliò da solo nella
    serra. si chiamava bit e doveva prendersi cura di una sola rosa. la
    corrente mancava e la sua batteria era quasi scarica. poteva spegnersi per
    conservare energia, oppure usare l'ultima carica per scaldare il vaso. bit
    ci pensò a lungo, poi accese la piccola resistenza e si sedette accanto al
    fiore. quando tornò il sole, un bambino pulì i vetri e mise il robot alla
    luce. bit riaprì gli occhi e vide davanti a sé un bocciolo rosso.""",

    """luca aveva paura di parlare davanti alla classe. quando la maestra lo
    chiamava, le parole si nascondevano in fondo alla gola. un giorno il nonno
    gli regalò un sasso liscio e gli disse che dentro c'era il coraggio di
    tutta la famiglia. il giorno della recita luca strinse il sasso nella tasca
    e raccontò la sua poesia fino all'ultimo verso. tornato a casa, ringraziò
    il nonno. il vecchio rise piano e confessò di averlo raccolto quella
    mattina lungo il fiume. il coraggio, spiegò, era sempre stato dentro di
    lui.""",

    """tanto tempo fa, in cima a una montagna, viveva un drago che collezionava
    campane. ne aveva di bronzo, di rame e d'argento, ma nessuna poteva suonare
    perché lui temeva di consumarle. una notte una pastorella salì a cercare le
    sue pecore nella nebbia. chiese al drago di suonare la campana più grande,
    così il gregge avrebbe ritrovato la strada. il drago esitò, poi tirò la
    corda. il suono riempì la valle e le pecore tornarono. da quel momento
    suonò ogni sera e scoprì che la musica condivisa non si consuma mai.""",
]


def normalize(text):
    text = text.replace("’", "'")
    return " ".join(text.lower().split())


STORIES = [normalize(s) for s in STORIES]

# The vocabulary is built from the stories, plus the basic alphabet.
SPECIALS = ["<PAD>", "<BOS>", "<EOS>"]
CHARS = sorted(set("".join(STORIES)) | set("abcdefghijklmnopqrstuvwxyz àèéìòù.,?!':;"))
VOCAB = SPECIALS + CHARS
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
CHAR_TO_ID = {token: i for i, token in enumerate(VOCAB)}
ID_TO_CHAR = {i: token for i, token in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)


def encode_text(text):
    unknown = sorted(set(ch for ch in text if ch not in CHAR_TO_ID))
    if unknown:
        raise ValueError(f"Unsupported characters: {unknown!r}")
    return [CHAR_TO_ID[ch] for ch in text]


def encode_story(story):
    """Predict every next character, then EOS.

    The one exception is BOS -> first letter: with no prompt there is no way
    to know which of the 10 stories is wanted, so it is not a target.
    """
    sequence = [BOS_ID] + encode_text(story) + [EOS_ID]
    inputs, labels = sequence[:-1], sequence[1:]
    labels[0] = -100
    if len(inputs) > BLOCK_SIZE:
        raise ValueError(
            f"Story length {len(inputs)} exceeds BLOCK_SIZE={BLOCK_SIZE}: "
            f"{story[:40]!r}..."
        )
    return inputs, labels


class StoryDataset(Dataset):
    def __init__(self, stories):
        self.samples = [encode_story(s) for s in stories]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_batch(batch):
    length = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        pad = length - len(x)
        xs.append(x + [PAD_ID] * pad)
        ys.append(y + [-100] * pad)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class CausalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)

    def forward(self, x):
        b, t, c = x.shape
        hd = c // N_HEAD
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, N_HEAD, hd).transpose(1, 2)
        k = k.view(b, t, N_HEAD, hd).transpose(1, 2)
        v = v.view(b, t, N_HEAD, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = CausalAttention()
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ffn = nn.Sequential(
            nn.Linear(D_MODEL, D_FF),
            nn.GELU(),
            nn.Linear(D_FF, D_MODEL),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.position = nn.Parameter(torch.randn(1, BLOCK_SIZE, D_MODEL) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock() for _ in range(N_LAYER)])
        self.final_ln = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE)

    def forward(self, input_ids):
        _, t = input_ids.shape
        if t > BLOCK_SIZE:
            raise ValueError(f"Input length {t} exceeds BLOCK_SIZE={BLOCK_SIZE}")
        x = self.embedding(input_ids) + self.position[:, :t, :]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_ln(x))


@torch.inference_mode()
def evaluate(model, dataset):
    """One forward pass per story.

    If the argmax is right at EVERY position, greedy decoding from any
    prefix of that story must reproduce the rest of it exactly.
    """
    model.eval()
    total_loss, total_tokens, wrong_chars, perfect = 0.0, 0, 0, 0
    for inputs, labels in dataset.samples:
        x = torch.tensor([inputs], device=DEVICE)
        y = torch.tensor(labels, device=DEVICE)
        logits = model(x)[0]
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        logits[:, [PAD_ID, BOS_ID]] = -float("inf")
        errors = int(((logits.argmax(-1) != y) & (y != -100)).sum().item())
        wrong_chars += errors
        perfect += int(errors == 0)
        total_tokens += int((y != -100).sum().item())
    return total_loss / total_tokens, wrong_chars, perfect


@torch.inference_mode()
def generate_story(model, prompt, temperature=0.0):
    """Continue `prompt` (the beginning of a story) until EOS."""
    prompt = normalize(prompt)
    ids = [BOS_ID] + encode_text(prompt)
    model.eval()
    while len(ids) <= BLOCK_SIZE:
        x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        logits = model(x)[0, -1].clone()
        logits[[PAD_ID, BOS_ID]] = -float("inf")
        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, 1).item())
        else:
            next_id = int(logits.argmax().item())
        if next_id == EOS_ID:
            break
        ids.append(next_id)
    return "".join(ID_TO_CHAR[i] for i in ids[1:])


def first_words(story, n):
    return " ".join(story.split()[:n])


def prefix_test(model, word_counts=(1, 3, 6)):
    """Real autoregressive generation from the first N words."""
    for n in word_counts:
        results = [generate_story(model, first_words(s, n)) == s for s in STORIES]
        print(f"First {n} word(s) -> whole story exact: {sum(results)}/{len(STORIES)}")


def save_checkpoint(model, epoch, loss, path=CHECKPOINT):
    torch.save(
        {
            "model": model.state_dict(),
            "vocab": VOCAB,
            "config": model_config(),
            "epoch": epoch,
            "train_loss": loss,
        },
        path,
    )


def model_config():
    return {
        "D_MODEL": D_MODEL, "N_HEAD": N_HEAD, "N_LAYER": N_LAYER,
        "D_FF": D_FF, "BLOCK_SIZE": BLOCK_SIZE, "VOCAB_SIZE": VOCAB_SIZE,
    }


def train(checkpoint_path=CHECKPOINT):
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    dataset = StoryDataset(STORIES)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch
    )

    model = TinyGPT().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    total_chars = sum(len(s) for s in STORIES)
    print(f"Device: {DEVICE} | stories: {len(STORIES)} | characters: {total_chars:,}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=-100
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        if epoch == 1 or epoch % CHECK_EVERY == 0 or epoch == MAX_EPOCHS:
            eval_loss, wrong, perfect = evaluate(model, dataset)
            print(
                f"Epoch {epoch:04d} | loss {eval_loss:.5f} | "
                f"wrong chars {wrong} | perfect stories {perfect}/{len(STORIES)}",
                flush=True,
            )
            save_checkpoint(model, epoch, eval_loss, checkpoint_path)
            if wrong == 0 and eval_loss < TARGET_LOSS:
                print("All stories memorized. Early stopping.")
                break

    print()
    prefix_test(model)
    print(f"Checkpoint saved: {Path(checkpoint_path).resolve()}")
    return model


def load_model(checkpoint_path=CHECKPOINT):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    if checkpoint.get("vocab") != VOCAB:
        raise ValueError("Checkpoint vocabulary does not match. Retrain the model.")
    if checkpoint["config"] != model_config():
        raise ValueError(f"Checkpoint architecture mismatch: {checkpoint['config']}")
    model = TinyGPT().to(DEVICE)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    print(f"Loaded epoch {checkpoint['epoch']} | loss {checkpoint['train_loss']:.6f}")
    return model


def chat(model):
    print("\nType the first words of a story. /list shows openings, /exit quits.")
    while True:
        try:
            text = input("\nStart > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if text.lower() in {"/exit", "exit", "quit"}:
            break
        if text == "/list":
            for story in STORIES:
                print(" -", first_words(story, 6), "...")
            continue
        if not text:
            continue
        try:
            print("\n" + generate_story(model, text))
        except ValueError as exc:
            print("Input error:", exc)


def main():
    parser = argparse.ArgumentParser(description="TinyGPT-IT Stories")
    parser.add_argument("--mode", choices=["train", "chat", "test"], default="train")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    args = parser.parse_args()

    if args.mode == "train":
        train(args.checkpoint)
        return

    model = load_model(args.checkpoint)
    if args.mode == "chat":
        chat(model)
    else:
        loss, wrong, perfect = evaluate(model, StoryDataset(STORIES))
        print(f"loss {loss:.5f} | wrong chars {wrong} | perfect {perfect}/{len(STORIES)}")
        prefix_test(model)


if __name__ == "__main__":
    main()
