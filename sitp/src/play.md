# Playground

## REPL

Try out <img class="icon" src="./assets/borscht.webp" alt="" style="aspect-ratio: 736 / 510;">`borscht` yourself! Everythings runs in browser, on WebGPU and WASM.

<!-- REPL shell, not wired to a runtime yet: custom.js answers Run (or
     Ctrl/Cmd+Enter) with a "not available" line. Styling: `.repl-*` in
     theme/css/custom.css. No blank lines inside, or markdown ends the block. -->
<div class="repl" data-soon>
<div class="repl-bar">
<span class="repl-dots"><i></i><i></i><i></i></span>
<span class="repl-title">python · borscht</span>
<span class="repl-status"><i></i>runtime offline</span>
</div>
<textarea class="repl-code" spellcheck="false" rows="6" aria-label="Code">import borscht
x = borscht.randn(3, 4)
w = borscht.randn(4, 2)
y = x @ w
print(y.shape)</textarea>
<div class="repl-actions">
<span class="repl-hint">Ctrl + Enter to run</span>
<button class="repl-run" type="button">Run</button>
</div>
<pre class="repl-out" aria-live="polite"><span class="repl-muted"># output appears here</span></pre>
</div>

See the API reference [here]().

<!-- Each card links to its demo at play/<name>.html. `data-soon` marks a demo
     that isn't built yet: custom.js swallows the click and nudges the card
     instead of navigating to a 404. Drop the attribute once the demo exists.
     Styling: `.play-*` in theme/css/custom.css. Keep each <div class="play-grid">
     free of blank lines, or markdown ends the HTML block early. -->

## Training and Inference

<div class="play-grid play-train">
<a class="play-card" href="play/xor.html" data-soon>
<span class="play-idx">01</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M14 30 C26 30 38 10 50 10" class="play-faint"/><circle cx="18" cy="12" r="4" class="play-fill"/><circle cx="46" cy="28" r="4" class="play-fill"/><circle cx="18" cy="28" r="4"/><circle cx="46" cy="12" r="4"/></svg>
<span class="play-name">xor</span>
<span class="play-desc">The smallest problem a line can't solve, and the smallest network that can.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/ffn.html" data-soon>
<span class="play-idx">02</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M14 14 L32 8 M14 14 L32 20 M14 14 L32 32 M14 26 L32 8 M14 26 L32 20 M14 26 L32 32 M32 8 L50 20 M32 20 L50 20 M32 32 L50 20" class="play-faint"/><circle cx="14" cy="14" r="3.5"/><circle cx="14" cy="26" r="3.5"/><circle cx="32" cy="8" r="3.5" class="play-fill"/><circle cx="32" cy="20" r="3.5" class="play-fill"/><circle cx="32" cy="32" r="3.5" class="play-fill"/><circle cx="50" cy="20" r="3.5"/></svg>
<span class="play-name">ffn</span>
<span class="play-desc">A feedforward network: stacked affine maps with nonlinearities in between.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/rnn.html" data-soon>
<span class="play-idx">03</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><rect x="24" y="18" width="16" height="12" rx="2" class="play-fill"/><path d="M28 18 C22 4 42 4 36 18"/><path d="M33 15 L36 18 L38 14"/><path d="M8 24 L22 24 M42 24 L56 24" class="play-faint"/></svg>
<span class="play-name">rnn</span>
<span class="play-desc">A recurrent network that reads a sequence one step at a time, carrying a hidden state.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/lstm.html" data-soon>
<span class="play-idx">04</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M6 10 L58 10"/><rect x="14" y="16" width="36" height="18" rx="2" class="play-faint"/><circle cx="22" cy="10" r="3.5" class="play-fill"/><circle cx="32" cy="25" r="3.5" class="play-fill"/><circle cx="42" cy="10" r="3.5" class="play-fill"/><path d="M22 13.5 L22 16 M32 21.5 L32 16 M42 13.5 L42 16" class="play-faint"/></svg>
<span class="play-name">lstm</span>
<span class="play-desc">Long short-term memory: a recurrent cell whose gates decide what to keep and forget.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/cnn.html" data-soon>
<span class="play-idx">05</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M11 35h0 M17 35h0 M23 35h0 M29 35h0 M35 35h0 M41 35h0 M47 35h0 M53 35h0 M11 25h0 M17 25h0 M23 25h0 M29 25h0 M35 25h0 M41 25h0 M47 25h0 M53 25h0 M11 15h0 M17 15h0 M23 15h0 M29 15h0 M35 15h0 M41 15h0 M47 15h0 M53 15h0 M11 5h0 M17 5h0 M23 5h0 M29 5h0 M35 5h0 M41 5h0 M47 5h0 M53 5h0" class="play-faint" stroke-width="3"/><path d="M11 35 L17 25 M17 35 L17 25 M23 35 L29 25 M29 35 L29 25 M35 35 L41 25 M41 35 L41 25 M47 35 L53 25 M53 35 L53 25 M17 25 L29 15 M29 25 L29 15 M41 25 L53 15 M53 25 L53 15 M29 15 L53 5 M53 15 L53 5"/><circle cx="11" cy="35" r="2.2" class="play-fill"/><circle cx="17" cy="35" r="2.2" class="play-fill"/><circle cx="23" cy="35" r="2.2" class="play-fill"/><circle cx="29" cy="35" r="2.2" class="play-fill"/><circle cx="35" cy="35" r="2.2" class="play-fill"/><circle cx="41" cy="35" r="2.2" class="play-fill"/><circle cx="47" cy="35" r="2.2" class="play-fill"/><circle cx="53" cy="35" r="2.2" class="play-fill"/><circle cx="17" cy="25" r="2.2" class="play-fill"/><circle cx="29" cy="25" r="2.2" class="play-fill"/><circle cx="41" cy="25" r="2.2" class="play-fill"/><circle cx="53" cy="25" r="2.2" class="play-fill"/><circle cx="29" cy="15" r="2.2" class="play-fill"/><circle cx="53" cy="15" r="2.2" class="play-fill"/><circle cx="53" cy="5" r="2.2" class="play-fill"/></svg>
<span class="play-name">cnn</span>
<span class="play-desc">WaveNet: stacked causal convolutions whose dilation doubles each layer, so the receptive field grows exponentially.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/nanogpt.html" data-soon>
<span class="play-idx">06</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M17 5 H47 V35 H17 Z" class="play-faint"/><path d="M17 5 H23 V11 H17 Z M17 11 H29 V17 H17 Z M17 17 H35 V23 H17 Z M17 23 H41 V29 H17 Z M17 29 H47 V35 H17 Z" class="play-fill"/><path d="M23 11 V35 M29 17 V35 M35 23 V35 M41 29 V35"/></svg>
<span class="play-name">nanogpt</span>
<span class="play-desc">A small GPT trained from scratch: causal self-attention, next-token prediction.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/nanochat.html" data-soon>
<span class="play-idx">07</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M8 6 H36 V20 H18 L12 25 V20 H8 Z" class="play-fill"/><path d="M28 16 H56 V30 H52 V35 L46 30 H28 Z"/><path d="M34 21 H50 M34 25 H44" class="play-faint"/></svg>
<span class="play-name">nanochat</span>
<span class="play-desc">The full pipeline to a chat model: pretraining, then finetuning for conversation.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/nanoreason.html" data-soon>
<span class="play-idx">08</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M8 20 L24 10 M8 20 L24 30 M24 30 L42 24 M24 30 L42 36 M42 4 L24 10" class="play-faint"/><path d="M8 20 L24 10 L42 16"/><circle cx="8" cy="20" r="3" class="play-fill"/><circle cx="24" cy="10" r="3" class="play-fill"/><circle cx="42" cy="16" r="3" class="play-fill"/><path d="M48 16 L51 19 L57 12"/></svg>
<span class="play-name">nanoreason</span>
<span class="play-desc">Teaching a small model to reason by rewarding the answers that check out.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/nanoagent.html" data-soon>
<span class="play-idx">09</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><rect x="6" y="13" width="16" height="14" rx="2" class="play-fill"/><rect x="42" y="13" width="16" height="14" rx="2"/><path d="M48 17 L45.5 20 L48 23 M52 17 L54.5 20 L52 23" class="play-faint"/><path d="M14 13 C18 2 46 2 50 13"/><path d="M46.5 10.5 L50 13 L50.5 8.8"/><path d="M50 27 C46 38 18 38 14 27"/><path d="M17.5 29.5 L14 27 L13.5 31.2"/></svg>
<span class="play-name">nanoagent</span>
<span class="play-desc">A small model in a loop: it calls tools, reads what comes back, and decides what to do next.</span>
<span class="play-foot"><span class="play-tag">train · infer</span><span class="play-go">demo soon</span></span>
</a>
</div>

## Inference

<div class="play-grid play-infer">
<a class="play-card" href="play/llama.html" data-soon>
<span class="play-idx">10</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><rect x="18" y="4" width="28" height="7" rx="1.5" class="play-fill"/><rect x="18" y="14" width="28" height="7" rx="1.5" class="play-fill"/><rect x="18" y="24" width="28" height="7" rx="1.5" class="play-fill"/><path d="M32 36 V31 M10 7.5 H18 M46 27.5 H54" class="play-faint"/></svg>
<span class="play-name">llama</span>
<span class="play-desc">Running open weights: a decoder-only transformer, one token at a time.</span>
<span class="play-foot"><span class="play-tag">infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/whale.html" data-soon>
<span class="play-idx">11</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M10 20 L24 20 M24 20 L42 5 M24 20 L42 35" class="play-faint"/><path d="M24 20 L42 15 M24 20 L42 25"/><circle cx="24" cy="20" r="3" class="play-fill"/><rect x="42" y="2" width="12" height="6" rx="1.5"/><rect x="42" y="12" width="12" height="6" rx="1.5" class="play-fill"/><rect x="42" y="22" width="12" height="6" rx="1.5" class="play-fill"/><rect x="42" y="32" width="12" height="6" rx="1.5"/></svg>
<span class="play-name">whale</span>
<span class="play-desc">A mixture of experts: a router sends each token to only a few of many.</span>
<span class="play-foot"><span class="play-tag">infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/nemo.html" data-soon>
<span class="play-idx">12</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M4 20 C8 12 12 12 16 20 S24 28 28 20" /><rect x="30" y="13" width="10" height="14" rx="1.5" class="play-fill"/><path d="M42 20 C46 12 50 12 54 20 S60 26 62 22"/></svg>
<span class="play-name">nemo</span>
<span class="play-desc">A hybrid of Mamba and attention: mostly state-space layers, with a few attention layers mixed in.</span>
<span class="play-foot"><span class="play-tag">infer</span><span class="play-go">demo soon</span></span>
</a>
<a class="play-card" href="play/marin.html" data-soon>
<span class="play-idx">13</span>
<svg class="play-glyph" viewBox="0 0 64 40" aria-hidden="true"><path d="M32 4 L32 28 L14 28 Z" class="play-fill"/><path d="M35 8 L50 28 L35 28 Z"/><path d="M6 33 C14 29 20 37 28 33 S42 29 50 33 S58 35 60 33" class="play-faint"/></svg>
<span class="play-name">marin</span>
<span class="play-desc">A fully open model, with its data, code, and training runs out in the open.</span>
<span class="play-foot"><span class="play-tag">infer</span><span class="play-go">demo soon</span></span>
</a>
</div>
