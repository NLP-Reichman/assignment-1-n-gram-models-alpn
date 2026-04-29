# Teammate Handoff — Assignment 1

## Your tasks: `eval()` (Part 1.3) and `generate()` (Part 1.4)

The foundation is already implemented. You only need to fill in these two functions in `assignment_1.ipynb`.

---

## What's already done (do not modify)

### `preprocess() -> list[str]`
Reads all 8 language CSV files from `data/`, collects every unique UTF-8 character, adds `<start>` and `<end>` tokens, returns a flat list.

### `build_lm(lang, n, smoothed) -> dict`
Builds a character-level n-gram language model.

**Structure of the returned dict:**
```python
{
  "ab": {"c": 0.5, "d": 0.4, "<unk>": 0.1},   # context -> {next_char: probability}
  "bc": {"a": 0.9, "<unk>": 0.1},
  "<unk>": {"<unk>": 1/V}                        # fallback for unseen contexts (smoothed only)
}
```

**Key rules:**
- Keys are strings of length `n-1` (joined characters), e.g. `"ab"` for trigram.
- For `n=1` (unigram), the context key is an empty string `""`.
- Each tweet is tokenized as: `['<start>'] * (n-1) + list(tweet_text) + ['<end>']`
- If `smoothed=True`: add-one smoothing applied; `<unk>` key in each context dict has `p = 1/V`; LM has a top-level `'<unk>'` key as fallback for unseen contexts.
- If `smoothed=False`: raw MLE probabilities, no `<unk>`.

---

## Your implementation: `eval(model, target_lang, n)`

**Goal:** Compute the **perplexity** of `model` on all tweets from `target_lang`.

**Steps:**
1. Load `data/{target_lang}.csv`, read tweets from the first column.
2. For each tweet, tokenize the same way as `build_lm`: `['<start>'] * (n-1) + list(text) + ['<end>']`.
3. For each position `i` from `n-1` to end:
   - `context = ''.join(tokens[i-(n-1):i])`
   - `next_tok = tokens[i]`
   - Look up `model.get(context, model['<unk>'])` to get the distribution.
   - Look up `dist.get(next_tok, dist['<unk>'])` to get the probability.
   - Accumulate `log(prob)`.
4. Perplexity = `exp(-1/N * sum_of_log_probs)` where `N` is total number of tokens scored.

**Perplexity formula:**
```
PP = exp( -1/N * sum( log(P(token_i | context_i)) ) )
```

Use `np.log` and `np.exp`.

---

## Your implementation: `generate(lang, n, prompt, number_of_tokens, r)`

**Goal:** Generate `number_of_tokens` characters using an **unsmoothed** LM (call `build_lm(lang, n, smoothed=False)`).

**Steps:**
1. Set random seed: `np.random.seed(r)`.
2. Build the unsmoothed LM: `lm = build_lm(lang, n, smoothed=False)`.
3. Initialize token list: `['<start>'] * (n-1) + list(prompt)`.
4. For each of the `number_of_tokens` steps:
   - `context = ''.join(tokens[-(n-1):])`  (last n-1 tokens, or `""` if n=1)
   - If context not in LM, stop or skip.
   - Get distribution dict for that context.
   - Sample next token using `np.random.choice(list(dist.keys()), p=list(dist.values()))`.
   - If sampled token is `<end>`, stop.
   - Append token to result.
5. Return the prompt + generated characters as a single string.

---

## Data format reminder

```python
import pandas as pd
df = pd.read_csv('data/en.csv')
tweets = df.iloc[:, 0].dropna().astype(str)  # first column, safe cast
```

---

## Quick sanity check

After implementing, run the test cell at the bottom of the notebook. Expected behavior:
- `eval(build_lm('en', 3, True), 'en', 3)` should give **lower** perplexity than `eval(build_lm('en', 3, True), 'fr', 3)` — the English model fits English better than French.
- `generate('en', 3, "I am", 20, 5)` should produce English-looking character sequences.
