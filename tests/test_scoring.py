import copy
import math
import warnings

import pytest
import torch
import transformers
from conftest import TINY_ENCODER, TINY_LM
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from tinydistill.teacher import NOT_SCORED, LabelScorer, _tensors, surface_variants


@pytest.fixture(scope="module")
def lm():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(TINY_LM).eval(), AutoTokenizer.from_pretrained(TINY_LM)


def logsumexp_by_label(scorer: LabelScorer, form_logps: list[float]) -> list[float]:
    out = []
    for li in range(len(scorer.task.labels)):
        xs = [x for x, owner in zip(form_logps, scorer.form_label, strict=True) if owner == li]
        m = max(xs)
        out.append(m + math.log(sum(math.exp(x - m) for x in xs)))
    return out


@torch.no_grad()
def reference(scorer: LabelScorer, text: str, head: str = "") -> list[float]:
    """Hand computation: one full forward pass per continuation over prompt + continuation, no cache, then
    the sum of log p(token | everything before it) over the continuation's tokens."""
    prompt = scorer.prefix_ids + scorer.text_ids(text, head)
    out = []
    for form in scorer.forms:
        ids = torch.tensor([prompt + form])
        logp = torch.log_softmax(scorer.model(ids).logits[0].float(), -1)
        out.append(sum(logp[len(prompt) + j - 1, t].item() for j, t in enumerate(form)))
    return out


@torch.no_grad()
def previous_implementation(scorer: LabelScorer, text: str, batch: int = 2) -> list[float]:
    """The scorer before tree attention (v0.1.0), applied to every continuation: extend a copy of the prompt
    cache with the text, then repeat it per continuation and score right-padded batches."""
    model, dev, arg = scorer.model, scorer.device, scorer._cache_arg  # the model's name for its cache
    cache = getattr(model(torch.tensor([scorer.prefix_ids]), use_cache=True), arg)
    out = model(torch.tensor([scorer.text_ids(text)]), use_cache=True, **{arg: cache})
    first_lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    scores: list[float] = []
    for start in range(0, len(scorer.forms), batch):
        chunk = scorer.forms[start : start + batch]
        m = max(len(c) for c in chunk)
        tokens = torch.zeros((len(chunk), m), dtype=torch.long, device=dev)
        mask = torch.zeros((len(chunk), m), dtype=torch.bool, device=dev)
        for i, c in enumerate(chunk):
            tokens[i, : len(c)] = torch.tensor(c)
            mask[i, : len(c)] = True
        total = first_lp[tokens[:, 0]]
        c2 = copy.deepcopy(cache)
        c2.batch_repeat_interleave(len(chunk))
        logits = model(tokens[:, :-1], use_cache=True, **{arg: c2}).logits
        lp = torch.log_softmax(logits.float(), -1).gather(-1, tokens[:, 1:, None])[..., 0]
        scores.extend((total + (lp * mask[:, 1:]).sum(-1)).tolist())
    return scores


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("forms", [True, False])
def test_multi_token_scores_match_hand_computation(lm, task, chat, forms):
    model, tok = lm
    scorer = LabelScorer(model, tok, task, use_chat_template=chat, surface_forms=forms)
    assert scorer.chat is chat
    assert max(len(ids) for ids in scorer.forms) >= 4  # genuinely multi-token labels
    assert len({len(ids) for ids in scorer.forms}) > 1  # of different lengths
    if not forms:
        assert scorer.form_label == list(range(len(task.labels)))  # one continuation per label
    for text in ["great product, would buy again", "meh", ""]:
        want = reference(scorer, text)
        assert scorer.form_scores(text).tolist() == pytest.approx(want, abs=1e-4)
        assert scorer.score(text) == pytest.approx(logsumexp_by_label(scorer, want), abs=1e-4)


def test_tree_scoring_equals_previous_implementation(lm, task):
    model, tok = lm
    # Labels that share leading tokens exercise the prefix tree.
    shared = type(task)(
        **{
            **task.__dict__,
            "labels": ["a", "b", "c", "d"],
            "verbalisations": ["card arrival", "card linking", "card about to expire", "cash"],
        }
    )
    scorer = LabelScorer(model, tok, shared)
    assert len(scorer._node_tokens) < sum(len(ids) - 1 for ids in scorer.forms)  # nodes are shared
    for text in ["where is my card", "x" * 50]:
        assert scorer.form_scores(text).tolist() == pytest.approx(
            previous_implementation(scorer, text), abs=1e-4
        )
        # repeated calls reuse the cropped prompt cache and give the same scores
        assert scorer.score(text) == pytest.approx(scorer.score(text), abs=1e-6)


def test_surface_variants_and_deduplication(lm, task):
    assert surface_variants("card arrival") == [
        "card arrival",
        " card arrival",
        "Card arrival",
        " Card arrival",
        "CARD ARRIVAL",
        " CARD ARRIVAL",
    ]
    assert surface_variants("Visa or Mastercard")[:2] == ["Visa or Mastercard", " Visa or Mastercard"]
    assert surface_variants("card arrival", ("lowercase", "capitalised")) == [
        "card arrival",
        " card arrival",
        "Card arrival",
        " Card arrival",
    ]
    assert surface_variants("Card", ()) == ["Card", " Card"]
    model, tok = lm
    scorer = LabelScorer(model, tok, task)
    assert len(set(map(tuple, scorer.forms))) == len(scorer.forms)  # identical tokenisations kept once
    assert all(ids[-1] == tok.eos_token_id for ids in scorer.forms)


class Biased(torch.nn.Module):
    """Wraps a causal LM and adds a fixed bias to its logits."""

    def __init__(self, model, bias):
        super().__init__()
        self.model, self.bias, self.config = model, bias, model.config

    def forward(self, *args, **kwargs):
        out = self.model(*args, **kwargs)
        out.logits = out.logits + self.bias
        return out


def test_label_gets_the_mass_of_its_capitalised_form(lm, task):
    model, tok = lm
    two = type(task)(
        **{**task.__dict__, "labels": ["pos", "neg"], "verbalisations": ["positive", "negative"]}
    )
    capital = tok("Positive", add_special_tokens=False)["input_ids"]
    lower = tok("positive", add_special_tokens=False)["input_ids"]
    assert capital[0] != lower[0]  # the forms start differently
    bias = torch.zeros(model.config.vocab_size)
    bias[capital + [tok.eos_token_id]] = 30.0  # the toy model wants to write "Positive"
    toy = Biased(model, bias).eval()

    exact = torch.tensor(LabelScorer(toy, tok, two, surface_forms=False).score("a review")).softmax(-1)
    covered = torch.tensor(LabelScorer(toy, tok, two).score("a review")).softmax(-1)
    assert covered[0] > 0.99  # with surface forms, "positive" gets the mass the model puts on "Positive"
    assert exact[0] < 0.9  # scoring only the name as written misses most of it


def test_labels_sharing_a_surface_form_are_rejected(lm, task):
    model, tok = lm
    clash = type(task)(**{**task.__dict__, "labels": ["a", "b"], "verbalisations": ["yes", "Yes"]})
    with pytest.raises(ValueError, match="share the surface form"):
        LabelScorer(model, tok, clash)


def test_fingerprint_changes_with_the_prompt(lm, task):
    model, tok = lm
    other = type(task)(**{**task.__dict__, "prompt": task.prompt.replace("Review", "Text")})
    assert LabelScorer(model, tok, task).fingerprint() != LabelScorer(model, tok, other).fingerprint()


def test_4bit_needs_cuda(task):
    from tinydistill.teacher import load_teacher

    with pytest.raises(SystemExit, match="CUDA"):
        load_teacher(TINY_LM, task, device="cpu", load_4bit=True)


def test_task_can_drop_uppercase_forms(lm, task):
    model, tok = lm
    full = LabelScorer(model, tok, task)
    lean = LabelScorer(
        model, tok, type(task)(**{**task.__dict__, "surface_forms": ("lowercase", "capitalised")})
    )
    names_only = LabelScorer(model, tok, type(task)(**{**task.__dict__, "surface_forms": ()}))
    assert len(names_only.forms) < len(lean.forms) < len(full.forms)
    upper = {tuple(tok(v.upper(), add_special_tokens=False)["input_ids"]) for v in task.verbalisations}
    assert not any(tuple(f[:-1]) in upper for f in lean.forms)
    assert lean.fingerprint() != full.fingerprint()


@pytest.mark.parametrize("max_tokens", [1, 60, 10_000])  # one text per pass, a few, all of them
def test_packing_several_texts_matches_one_at_a_time(lm, task, max_tokens):
    model, tok = lm
    texts = ["short", "a somewhat longer text with more tokens in it", "", "mid length text here", "x"]
    one = LabelScorer(model, tok, task)
    packed = LabelScorer(model, tok, task, max_tokens=max_tokens)
    want = torch.stack([one.form_scores(t) for t in texts])
    torch.testing.assert_close(packed.form_scores_many(texts), want, atol=1e-4, rtol=0)
    torch.testing.assert_close(
        torch.tensor(packed.score_many(texts)), torch.tensor([one.score(t) for t in texts]), atol=1e-4, rtol=0
    )


def test_packing_with_empty_texts_and_no_suffix(lm, task):
    # Without a chat template and with {text} at the very end, an empty text has no tokens at all, so the
    # prompt itself predicts the first label token.
    model, tok = lm
    bare = type(task)(**{**task.__dict__, "prompt": "Options:\n{labels}\nReview: {text}"})
    scorer = LabelScorer(model, tok, bare, use_chat_template=False, max_tokens=10_000)
    assert scorer.suffix == "" and scorer.text_ids("") == []
    texts = ["", "good", ""]
    got = scorer.form_scores_many(texts)
    for t, row in zip(texts, got, strict=True):
        assert row.tolist() == pytest.approx(reference(scorer, t), abs=1e-4)


def test_few_shot_examples_go_into_the_cached_prompt(lm, task):
    model, tok = lm
    shots = type(task)(
        **{**task.__dict__, "prompt": "Options:\n{labels}\n{examples}\n\nReview: {text}\nAnswer:"}
    )
    plain = LabelScorer(model, tok, shots)
    few = LabelScorer(model, tok, shots, examples=[("loved every minute", 0), ("dull and slow", 1)])
    assert len(few.prefix_ids) > len(plain.prefix_ids)
    assert "loved every minute" in tok.decode(few.prefix_ids)
    assert few.fingerprint() != plain.fingerprint()
    assert few.form_scores("fine").tolist() == pytest.approx(reference(few, "fine"), abs=1e-4)


def test_a_prompt_longer_than_the_teacher_is_rejected(lm, task):
    model, tok = lm
    shots = type(task)(**{**task.__dict__, "prompt": "{labels}\n{examples}\n{text}"})
    many = [("word " * 50, i % 3) for i in range(model.config.max_position_embeddings // 10)]
    with pytest.raises(ValueError, match="more than the teacher"):
        LabelScorer(model, tok, shots, examples=many)


def test_a_prompt_with_no_tokens_before_the_text_is_rejected(lm, task):
    """Without a chat template and a BOS token, a prompt that starts with {text} leaves nothing to cache."""
    model, tok = lm
    tok = copy.deepcopy(tok)
    tok.bos_token = None
    assert tok.bos_token_id is None
    first = type(task)(**{**task.__dict__, "prompt": "{text}\n{labels}\nAnswer:"})
    with pytest.raises(ValueError, match="before {text}"):
        LabelScorer(model, tok, first, use_chat_template=False).score("nice")


@pytest.mark.parametrize(
    "arch", ["MistralForCausalLM", "PhiForCausalLM", "Gemma2ForCausalLM", "GPT2LMHeadModel"]
)
def test_other_teacher_architectures(arch, task):
    """Tree and packed scoring are exact for other model families too, so any causal LM can be the teacher."""
    name = f"hf-internal-testing/tiny-random-{arch}"
    model, tok = AutoModelForCausalLM.from_pretrained(name).eval(), AutoTokenizer.from_pretrained(name)
    scorer = LabelScorer(model, tok, task, max_tokens=10_000)
    texts = ["great product, would buy again", "meh"]
    got = scorer.form_scores_many(texts)
    for t, row in zip(texts, got, strict=True):
        assert row.tolist() == pytest.approx(reference(scorer, t), abs=1e-3)


def test_ensemble_averages_probabilities():
    from tinydistill.teacher import combine_scores

    one = [0.0, -1.0, -2.0]
    assert combine_scores([one]) == one  # a single teacher is passed through unchanged
    # teacher 1: [0.5, 0.5]; teacher 2: [0.75, 0.25] -> mean [0.625, 0.375]
    got = combine_scores([[0.0, 0.0], [math.log(3.0), 0.0]])
    assert got == pytest.approx([math.log(0.625), math.log(0.375)], abs=1e-12)


def test_chunked_prompt_prefix_gives_the_same_scores(lm, task):
    model, tok = lm
    whole = LabelScorer(model, tok, task)
    chunked = LabelScorer(model, tok, task)
    chunked._encode_prefix(chunk=3)  # many small chunks
    assert len(chunked.prefix_ids) > 6
    for text in ["fine", "a longer review that says rather more"]:
        assert chunked.form_scores(text).tolist() == pytest.approx(whole.form_scores(text).tolist(), abs=1e-4)


@pytest.fixture
def multi_task(task):
    return type(task)(
        **{
            **task.__dict__,
            "labels": ["price", "delivery", "quality"],
            "verbalisations": ["the price", "delivery", "product quality"],
            "multi_label": True,
            "prompt": "Review: {text}\nDoes the review talk about {label}? Answer yes or no.",
        }
    )


@pytest.mark.parametrize("chat", [True, False])
def test_multi_label_scores_are_yes_no_log_odds(lm, multi_task, chat):
    model, tok = lm
    scorer = LabelScorer(model, tok, multi_task, use_chat_template=chat, max_tokens=10_000)
    assert set(scorer.form_answer) == {0, 1} and set(scorer.form_label) == {0, 1, 2}
    texts = ["cheap but it broke after a week", "fine"]
    for text, row, got in zip(texts, scorer.form_scores_many(texts), scorer.score_many(texts), strict=True):
        want = reference(scorer, text)
        assert row.tolist() == pytest.approx(want, abs=1e-4)
        for li in range(3):  # log P(yes forms) - log P(no forms), from the hand computation
            yes = [
                w
                for w, lab, a in zip(want, scorer.form_label, scorer.form_answer, strict=True)
                if lab == li and a == 0
            ]
            no = [
                w
                for w, lab, a in zip(want, scorer.form_label, scorer.form_answer, strict=True)
                if lab == li and a == 1
            ]
            assert got[li] == pytest.approx(
                math.log(sum(map(math.exp, yes))) - math.log(sum(map(math.exp, no))), abs=1e-4
            )


def test_multi_label_ensemble_averages_per_label_probabilities():
    from tinydistill.teacher import combine_scores

    # label 1: p = 0.5 and 0.9 -> 0.7; label 2: p = 0.2 and 0.2 -> 0.2
    got = combine_scores([[0.0, math.log(0.25)], [math.log(9.0), math.log(0.25)]], multi_label=True)
    assert got == pytest.approx([math.log(0.7 / 0.3), math.log(0.25)], abs=1e-12)


def test_ensembles_of_unscored_or_certain_labels_stay_finite():
    """A label no member scored (outside every member's shortlist) and multi-label log-odds too large for
    a probability in float64 give finite scores, so the label files stay valid JSON."""
    import json

    from tinydistill.teacher import combine_scores

    got = combine_scores([[0.0, NOT_SCORED], [0.0, NOT_SCORED]])
    assert got == pytest.approx([0.0, NOT_SCORED])
    got = combine_scores([[40.0, -40.0], [50.0, -50.0]], multi_label=True)
    odds = 40 + math.log(2) - math.log1p(math.exp(-10))  # P(no) = (e^-40 + e^-50) / 2, P(yes) ~ 1
    assert got == pytest.approx([odds, -odds], abs=1e-9)
    json.dumps(got, allow_nan=False)


def test_end_of_turn_comes_from_the_chat_template(lm):
    from tinydistill.teacher import end_of_turn

    _, tok = lm
    assert end_of_turn(tok, True) == [tok.eos_token_id]  # Llama 2 style: "[/INST] answer </s>"
    assert end_of_turn(tok, False) == [tok.eos_token_id]
    other = AutoTokenizer.from_pretrained(TINY_LM)  # a template whose turns end with a different token
    other.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    other.add_special_tokens({"additional_special_tokens": ["<|end|>", "<|user|>", "<|assistant|>"]})
    assert end_of_turn(other, True) == [other.convert_tokens_to_ids("<|end|>")]


class FixedShortlist:
    """Candidate labels chosen by hand, per text."""

    def __init__(self, picks: dict[str, list[int]]):
        self.picks = picks

    def __call__(self, texts):
        return [self.picks[t] for t in texts]

    def fingerprint(self):
        return {"picks": sorted(self.picks.items())}


@pytest.mark.parametrize(
    "max_tokens", [1, 10_000]
)  # texts with different shortlists alone and packed together
def test_shortlisted_labels_score_as_without_a_shortlist(lm, task, max_tokens):
    model, tok = lm
    picks = {"short": [0, 1, 2], "a longer text with several tokens": [1], "mid text": [0, 2], "": [2]}
    full = LabelScorer(model, tok, task)
    short = LabelScorer(model, tok, task, max_tokens=max_tokens, shortlist=FixedShortlist(picks))
    texts = list(picks)
    got = short.score_many(texts)
    for t, row in zip(texts, got, strict=True):
        want = full.score(t)
        for li in range(len(task.labels)):
            if li in picks[t]:
                assert row[li] == pytest.approx(want[li], abs=1e-4)
            else:
                assert row[li] < NOT_SCORED / 2  # logsumexp over its unscored forms
    assert short.fingerprint() != full.fingerprint()


def test_shortlist_of_every_label_equals_no_shortlist(lm, task):
    model, tok = lm
    texts = ["good", "bad", "fine I guess"]
    every = FixedShortlist({t: [0, 1, 2] for t in texts})
    torch.testing.assert_close(
        torch.tensor(LabelScorer(model, tok, task, max_tokens=10_000, shortlist=every).score_many(texts)),
        torch.tensor(LabelScorer(model, tok, task).score_many(texts)),
        atol=1e-4,
        rtol=0,
    )


def test_shortlist_picks_k_labels_per_text(task):
    from tinydistill.shortlist import Shortlist

    s = Shortlist(task, 2, TINY_ENCODER)
    picks = s(["good", "bad", "fine I guess"])
    assert all(len(p) == 2 and p == sorted(set(p)) and set(p) <= {0, 1, 2} for p in picks)
    assert Shortlist(task, 9, TINY_ENCODER)(["x"]) == [[0, 1, 2]]  # K above the label count: all labels


def test_shortlist_keep_adds_catch_all_labels(task):
    from tinydistill.shortlist import Shortlist

    plain = Shortlist(task, 1, TINY_ENCODER)
    kept = Shortlist(task, 1, TINY_ENCODER, keep=["neutral"])
    texts = ["good", "bad", "fine I guess"]
    n = task.labels.index("neutral")
    for p, k in zip(plain(texts), kept(texts), strict=True):
        assert k == sorted(set(p) | {n}) and n in k
    assert kept.fingerprint() != plain.fingerprint() and "keep" not in plain.fingerprint()
    with pytest.raises(SystemExit, match="unknown label ids"):
        Shortlist(task, 1, TINY_ENCODER, keep=["nope"])


SHOTS = "Is this review positive, negative or neutral?\n{labels}\n{examples}\n\nReview: {text}\nAnswer:"
POOL = [("good film", 0), ("bad film", 1), ("great movie", 0), ("awful plot", 1), ("so-so, I guess", 2)]


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason="the hashes were recorded with transformers 5, whose tokenizers give other prompt ids",
)
def test_fingerprints_without_similar_examples_are_unchanged(lm, task):
    """Computed before --few-shot-similar existed: a change here would invalidate every score cache."""
    from tinydistill.teacher import quick_key

    model, tok = lm
    shots = type(task)(**{**task.__dict__, "prompt": SHOTS})
    ex = [("loved every minute", 0), ("dull and slow", 1)]
    assert LabelScorer(model, tok, shots).fingerprint() == "ac0cb7ec91ad7f16"
    assert LabelScorer(model, tok, shots, examples=ex).fingerprint() == "b526d1648fcf4ce3"
    assert quick_key(TINY_LM, shots, "cpu", False) == "854e5033fb6a9e5a"
    assert quick_key(TINY_LM, shots, "cpu", False, ex) == "dc63cf90d4cad23d"


def test_retrieved_examples_are_the_most_similar_most_similar_last():
    from tinydistill.shortlist import Retriever

    r = Retriever(POOL, 3, TINY_ENCODER)
    texts = ["a good movie", "terrible acting"]
    sims = r.embed(texts) @ r.embed([t for t, _ in POOL]).T
    for got, row in zip(r(texts), sims.tolist(), strict=True):
        assert got == [POOL[j] for j in sorted(range(len(POOL)), key=row.__getitem__)[-3:]]


def test_a_text_is_never_its_own_example():
    from tinydistill.shortlist import Retriever

    pool = [*POOL, ("good film", 0)]  # also as a duplicate
    got = Retriever(pool, len(pool), TINY_ENCODER)(["good film", "unseen text"])
    assert sorted(got[0]) == sorted(POOL[1:]) and sorted(got[1]) == sorted(pool)
    assert Retriever([("good film", 0)], 2, TINY_ENCODER)(["good film"]) == [[]]


@pytest.mark.parametrize("chat", [True, False])
def test_similar_examples_score_as_the_full_prompt(lm, task, chat):
    from tinydistill.shortlist import Retriever

    model, tok = lm
    shots = type(task)(**{**task.__dict__, "prompt": SHOTS})
    r = Retriever(POOL, 2, TINY_ENCODER)
    scorer = LabelScorer(model, tok, shots, use_chat_template=chat, max_tokens=10_000, similar=r)
    texts = ["a good movie", "awful plot", ""]  # "awful plot" is in the pool
    got = scorer.form_scores_many(texts)  # packed into one pass, each text with its own examples
    prefixes = set()
    for t, head, ex, row in zip(texts, scorer.heads(texts), r(texts), got, strict=True):
        assert len(ex) == 2 and t not in {e for e, _ in ex}
        assert row.tolist() == pytest.approx(reference(scorer, t, head), abs=1e-4)
        full = shots.render(t, ex)  # the prompt with the text's own examples, written out in full
        if chat:
            full = tok.apply_chat_template(
                [{"role": "user", "content": full}], tokenize=False, add_generation_prompt=True
            )
        rest = head + t + scorer.suffix  # what is not cached
        assert full.endswith(rest) and ex[-1][0] in head
        prefixes.add(full[: len(full) - len(rest)])
    (prefix,) = prefixes  # the cached prefix is the same for every text and stops at {examples}
    assert "Examples" not in prefix
    bos = [] if scorer.chat or tok.bos_token_id is None else [tok.bos_token_id]
    assert scorer.prefix_ids == bos + tok(prefix, add_special_tokens=False)["input_ids"]
    plain = LabelScorer(model, tok, shots, use_chat_template=chat)
    fewer = LabelScorer(model, tok, shots, use_chat_template=chat, similar=Retriever(POOL, 1, TINY_ENCODER))
    assert len({scorer.fingerprint(), plain.fingerprint(), fewer.fingerprint()}) == 3


def test_similar_examples_need_examples_before_text(lm, task):
    from tinydistill.shortlist import Retriever

    model, tok = lm
    after = type(task)(**{**task.__dict__, "prompt": "{labels}\nReview: {text}\n{examples}\nAnswer:"})
    with pytest.raises(ValueError, match="before"):
        LabelScorer(model, tok, after, similar=Retriever(POOL, 2, TINY_ENCODER))


def test_example_sets_are_consecutive_buckets_of_the_most_similar():
    from tinydistill.shortlist import Retriever

    r = Retriever(POOL, 2, TINY_ENCODER, sets=2)
    texts = ["a good movie", "awful plot"]  # "awful plot" is in the pool: 4 others
    sims = r.embed(texts) @ r.embed([t for t, _ in POOL]).T
    buckets = []
    for k in range(2):
        r.bucket = k
        buckets.append(r(texts))
    for i, (t, row) in enumerate(zip(texts, sims.tolist(), strict=True)):
        ranked = [POOL[j] for j in sorted(range(len(POOL)), key=row.__getitem__, reverse=True)]
        ranked = [e for e in ranked if e[0] != t]  # most similar first, never the text itself
        assert buckets[0][i] == ranked[:2][::-1] and buckets[1][i] == ranked[2:4][::-1]  # most similar last
    r.bucket = 0
    assert r.fingerprint() != Retriever(POOL, 2, TINY_ENCODER).fingerprint()  # set 0 of 2 is cached apart
    one = Retriever(POOL, 2, TINY_ENCODER, sets=1)
    assert one(texts) == Retriever(POOL, 2, TINY_ENCODER)(texts) and "bucket" not in one.fingerprint()


@pytest.mark.parametrize("chat", [True, False])
def test_example_set_members_score_their_own_bucket(lm, task, chat):
    from tinydistill.shortlist import Retriever
    from tinydistill.teacher import Ensemble, combine_scores, prompt_members

    model, tok = lm
    shots = type(task)(**{**task.__dict__, "prompt": SHOTS})
    r = Retriever(POOL, 2, TINY_ENCODER, sets=2)
    members = prompt_members(LabelScorer(model, tok, shots, use_chat_template=chat, similar=r), [])
    assert len(members) == 2 and [m.similar.bucket for m in members] == [0, 1]
    assert members[1].model is model and members[1]._prefix_cache is members[0]._prefix_cache
    texts = ["a good movie", "awful plot", ""]
    single = []  # each bucket as a teacher of its own
    for k, member in enumerate(members):
        own = Retriever(POOL, 2, TINY_ENCODER, sets=2)
        own.bucket = k
        alone = LabelScorer(model, tok, shots, use_chat_template=chat, similar=own)
        assert alone.fingerprint() == member.fingerprint()
        assert member.heads(texts) == [shots.shots(ex) + member.middle for ex in own(texts)]
        for t, head, row in zip(texts, member.heads(texts), member.form_scores_many(texts), strict=True):
            assert row.tolist() == pytest.approx(reference(member, t, head), abs=1e-4)
        single.append(alone.score_many(texts))
    assert len({m.fingerprint() for m in members}) == 2
    for got, *per in zip(Ensemble(members).score_many(texts), *single, strict=True):
        assert got == pytest.approx(combine_scores(per), abs=1e-9)


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason="the hashes were recorded with transformers 5, whose tokenizers give other prompt ids",
)
def test_one_example_set_keeps_the_fingerprint_and_scores(lm, task):
    """Recorded before --few-shot-sets existed: one set must reuse every cache of --few-shot-similar."""
    from tinydistill.shortlist import Retriever
    from tinydistill.teacher import load_teacher, prompt_members, quick_key

    model, tok = lm
    shots = type(task)(**{**task.__dict__, "prompt": SHOTS})
    scorer = LabelScorer(model, tok, shots, similar=Retriever(POOL, 2, TINY_ENCODER, sets=1))
    assert prompt_members(scorer, []) == [scorer]
    assert scorer.fingerprint() == "01eecbc1416c7acf"
    args = (TINY_LM, shots, "cpu", False, POOL)
    assert quick_key(*args, similar=2, similar_model=TINY_ENCODER) == "5c1ddb6df7f1fa1d"
    assert quick_key(*args, similar=2, similar_model=TINY_ENCODER, similar_sets=1) == "5c1ddb6df7f1fa1d"
    before = [[-40.5956793023525, -20.82750732257472, -62.15195955521885]]
    before += [[-40.59447630414402, -20.828520073733095, -62.1493730147607]]
    for got, want in zip(scorer.score_many(["a good movie", "awful plot"]), before, strict=True):
        assert got == pytest.approx(want, abs=1e-5)
    loaded = load_teacher(TINY_LM, shots, "cpu", examples=POOL, similar=2, similar_model=TINY_ENCODER)
    assert loaded.fingerprint() == "01eecbc1416c7acf"


@pytest.fixture(scope="module")
def hybrid(lm):
    """A tiny random Qwen3.5 (linear-attention layers between full-attention ones), built from a config."""
    from transformers import AutoConfig

    tok = lm[1]
    cfg = AutoConfig.for_model(
        "qwen3_5_text",
        vocab_size=len(tok),
        pad_token_id=0,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        full_attention_interval=2,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval(), tok


@pytest.fixture(scope="module")
def sliding(lm):
    """A tiny random Gemma 4 whose sliding-window layers see 8 tokens, fewer than any prompt here, and whose
    last layer reuses an earlier layer's keys and values."""
    from transformers import AutoConfig

    tok = lm[1]
    cfg = AutoConfig.for_model(
        "gemma4_text",
        vocab_size=len(tok),
        vocab_size_per_layer_input=len(tok),
        hidden_size_per_layer_input=8,
        pad_token_id=0,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        sliding_window=8,
        num_kv_shared_layers=1,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval(), tok


def unpackable(name):
    model_type = {"hybrid": "qwen3_5_text", "sliding": "gemma4_text"}[name]
    return pytest.param(
        name,
        marks=pytest.mark.skipif(
            model_type not in CONFIG_MAPPING, reason=f"this transformers version has no {model_type} models"
        ),
    )


@pytest.mark.parametrize("teacher", [unpackable("hybrid"), unpackable("sliding")])
def test_unpackable_teachers_score_texts_as_batch_rows(lm, teacher, task, request):
    """Linear-attention layers ignore the packing mask and cannot roll their state back, and sliding-window
    layers drop old tokens, so such teachers run each text and each continuation as a batch row of its own;
    the scores equal a plain forward pass over prompt + text + continuation."""
    model, tok = request.getfixturevalue(teacher)
    shots = type(task)(**{**task.__dict__, "prompt": SHOTS})
    texts = ["great product, would buy again", "", "meh", "bad", "", "awful", "ok then", "a"]
    scorer = LabelScorer(model, tok, shots, examples=POOL, max_tokens=12)  # several passes per length
    scorer._encode_prefix()
    assert not scorer._packable and len(scorer.prefix_ids) > 40  # the prompt is longer than the window
    before = [t.clone() for t in _tensors(scorer._prefix_cache)]
    got = scorer.form_scores_many(texts)
    assert len({len(scorer.text_ids(t)) for t in texts}) < len(texts)  # texts of the same length share passes
    for t, row in zip(texts, got, strict=True):
        assert row.tolist() == pytest.approx(reference(scorer, t), abs=1e-4)
    after = list(_tensors(scorer._prefix_cache))
    assert len(after) == len(before) and all(torch.equal(x, y) for x, y in zip(before, after, strict=True))
    # one row per pass, one text at a time, and everything in one pass give the same scores
    ids = [scorer.text_ids(t) for t in texts]
    alone = [scorer._score_batched([x], [scorer._full], rows_bytes=1)[0] for x in ids]
    torch.testing.assert_close(torch.stack(alone), got, atol=1e-4, rtol=0)
    scorer.max_tokens = 10_000
    torch.testing.assert_close(scorer.form_scores_many(texts), got, atol=1e-4, rtol=0)
    # a shortlist scores only its labels
    picks = {"meh": [1], "bad": [0, 2], "": [2], "a": [0, 1, 2]}
    short = LabelScorer(model, tok, shots, examples=POOL, shortlist=FixedShortlist(picks))
    for t, row in zip(picks, short.score_many(list(picks)), strict=True):
        want = scorer.score(t)
        for li in range(len(task.labels)):
            if li in picks[t]:
                assert row[li] == pytest.approx(want[li], abs=1e-4)
            else:
                assert row[li] < NOT_SCORED / 2
    plain = LabelScorer(*lm, task)
    plain.form_scores("x")
    assert plain._packable  # plain attention layers still pack


@pytest.mark.parametrize("teacher", ["lm", unpackable("hybrid"), unpackable("sliding")])
@pytest.mark.parametrize("wrapped", [False, True])
def test_the_cache_goes_to_the_model_under_the_name_it_takes(teacher, wrapped, task, request):
    """transformers renamed ``past_key_values`` to ``cache`` and warns that it stops taking the old name in
    5.40: no pass, packed or as batch rows, gives the cache under a name the model warns about, also
    through a wrapper whose forward names neither."""
    model, tok = request.getfixturevalue(teacher)
    if wrapped:
        model = Biased(model, torch.zeros(model.config.vocab_size))
    scorer = LabelScorer(model, tok, task)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*past_key_values")
        scorer.form_scores_many(["great product, would buy again", "", "meh"])


@pytest.mark.parametrize("teacher", [unpackable("hybrid"), unpackable("sliding")])
def test_unpackable_teachers_score_multi_label_and_similar_examples(lm, teacher, task, multi_task, request):
    from tinydistill.shortlist import Retriever

    model, tok = request.getfixturevalue(teacher)
    texts = ["the price was fine but delivery slow", "", "quality", "price"]
    multi = LabelScorer(model, tok, multi_task, max_tokens=40)
    for t, row in zip(texts, multi.form_scores_many(texts), strict=True):
        assert row.tolist() == pytest.approx(reference(multi, t), abs=1e-4)
    shots = type(task)(**{**task.__dict__, "prompt": SHOTS})
    similar = LabelScorer(model, tok, shots, similar=Retriever(POOL, 2, TINY_ENCODER))
    texts = ["a good movie", "awful plot", ""]  # each text with its own examples after the cached prefix
    for t, head, row in zip(texts, similar.heads(texts), similar.form_scores_many(texts), strict=True):
        assert row.tolist() == pytest.approx(reference(similar, t, head), abs=1e-4)
