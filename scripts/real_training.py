"""Small character decoder with explicit vector-Jacobian products for each layer."""
import numpy as np

# Original three-beat verses, one line per example. Hold out complete
# lines, not overlapping windows. Punctuation depends on position.
TRAIN = """sea, sky, sun.
red, red, sky.
sun, sun, sea.
red, sun, red.
sea, sun, sky.
sky, sea, red.
sky, sun, sun.
sun, sea, sky.
red, sky, sea.
sea, sea, sky.
sky, red, sun.
sun, sky, red.
sun, sky, sky.
red, sea, red.
sky, sea, sea.
red, sky, red."""
VALID = """sun, sun, sky.
sea, red, red.
red, sea, sky.
sky, sea, sun."""
TEST = """red, sun, sky.
sky, sky, sea.
sea, sky, red.
sun, sea, sun.
sky, sun, sea.
sea, red, sky."""
ALPHABET = ''.join(sorted(set((TRAIN + VALID + TEST).replace('\n', ''))))

BUGS = ('lr-too-high', 'zero-grad-missing', 'causal-mask-missing', 'target-shift',
        'softmax-axis', 'position-missing', 'train-val-leak', 'no-warmup')


def config(seed):
    return dict(vocabSize=len(ALPHABET), contextLength=13, dModel=16, numHeads=2,
                numLayers=1, dFF=32, tieWeights=True, bias=True, seed=seed,
                residual=True, layerNorm=True, postLn=False, bug=None,
                corpus="tide-v1", steps=100, batchSize=12, lr=.024, warmup=16,
                beta1=.9, beta2=.99, eps=1e-8, weightDecay=.01)


def init_params(config):
    c = config
    rng = np.random.default_rng(c['seed'])
    d, f, layers = c['dModel'], c['dFF'], c['numLayers']
    params = {}

    def matrix(key, rows, cols, project=False):
        scale = .02 / np.sqrt(2 * layers) if project else .02
        params[key] = rng.normal(0, scale, (rows, cols))

    def norm(key):
        if c.get('layerNorm', True):
            params[key+'_g'] = np.ones(d)
            params[key+'_b'] = np.zeros(d)

    matrix('wte', c['vocabSize'], d)
    matrix('wpe', c['contextLength'], d)
    for i in range(layers):
        prefix = f'{i}.'
        norm(prefix+'ln1')
        norm(prefix+'ln2')
        for name, a, b in [('qkv', d, 3*d), ('proj', d, d), ('fc', d, f), ('proj2', f, d)]:
            matrix(prefix+'w_'+name, a, b, name.startswith('proj'))
            if c['bias']:
                params[prefix+'b_'+name] = np.zeros(b)
    norm('lnf')
    if not c['tieWeights']:
        matrix('head', c['vocabSize'], d)
    return params


def forward(c, params, ids):
    """Return logits and their pullback. Every closure captures its own activations."""
    batch, length = ids.shape
    heads, d = c['numHeads'], c['dModel']
    width = d // heads
    bug = c.get('bug')
    residual = c.get('residual', True)
    post = c.get('postLn', False)
    grads = {k: np.zeros_like(v) for k, v in params.items()}

    def affine(x, key):
        prefix, name = key.split('.')
        wk, bk = prefix+'.w_'+name, prefix+'.b_'+name
        w = params[wk]

        def back(g):
            grads[wk] += x.reshape(-1, len(w)).T @ g.reshape(-1, w.shape[1])
            if bk in grads:
                grads[bk] += g.sum(axis=(0, 1))
            return g @ w.T

        return x @ w + params.get(bk, 0), back

    def norm(x, key):
        if not c.get('layerNorm', True):
            return x, lambda g: g
        gain, bias = key+'_g', key+'_b'
        centered = x - x.mean(axis=-1, keepdims=True)
        inv = (np.mean(centered**2, axis=-1, keepdims=True) + 1e-5)**(-.5)
        z = centered * inv

        def back(g):
            grads[gain] += (g*z).sum(axis=(0, 1))
            grads[bias] += g.sum(axis=(0, 1))
            h = g * params[gain]
            return inv * (h - h.mean(-1, keepdims=True) - z*(h*z).mean(-1, keepdims=True))

        return z * params[gain] + params[bias], back

    def mlp(x, prefix):
        u, fc_back = affine(x, prefix+'fc')
        scale = u.dtype.type(np.sqrt(2/np.pi))
        t = np.tanh(scale*(u + .044715*u**3))
        y, proj_back = affine(.5*u*(1+t), prefix+'proj2')

        def back(g):
            deriv = .5*(1+t) + .5*u*(1-t*t)*scale*(1+3*.044715*u*u)
            return fc_back(proj_back(g)*deriv)

        return y, back

    def attention(x, prefix):
        def split(a):
            return a.reshape(batch, length, heads, width).swapaxes(1, 2)

        def join(a):
            return a.swapaxes(1, 2).reshape(batch, length, d)

        qkv, qkv_back = affine(x, prefix+'qkv')
        q, k, v = map(split, np.split(qkv, 3, axis=-1))
        scores = (q @ k.swapaxes(-1, -2)) / q.dtype.type(np.sqrt(width))
        if bug != 'causal-mask-missing':
            scores[:, :, *np.triu_indices(length, 1)] = -np.inf
        axis = -2 if bug == 'softmax-axis' else -1
        p = np.exp(scores - scores.max(axis, keepdims=True))
        p /= p.sum(axis, keepdims=True)
        y, proj_back = affine(join(p @ v), prefix+'proj')

        def back(g):
            h = split(proj_back(g))
            dv = p.swapaxes(-1, -2) @ h
            dp = h @ v.swapaxes(-1, -2)
            ds = p*(dp - (p*dp).sum(axis, keepdims=True)) / q.dtype.type(np.sqrt(width))
            dq, dk = ds @ k, ds.swapaxes(-1, -2) @ q
            return qkv_back(np.concatenate([join(dq), join(dk), join(dv)], axis=-1))

        return y, back

    def sublayer(x, prefix, op, ln):
        h, before = (x, None) if post else norm(x, prefix+ln)
        y, inner = op(h, prefix)
        if residual:
            y = x + y
        if post:
            y, after = norm(y, prefix+ln)

        def back(g):
            if post:
                g = after(g)
            h = inner(g)
            if not post:
                h = before(h)
            return h + g if residual else h

        return y, back

    x = params['wte'][ids]
    if bug != 'position-missing':
        x = x + params['wpe'][:length]
    pullbacks = []
    for i in range(c['numLayers']):
        for op, ln in [(attention, 'ln1'), (mlp, 'ln2')]:
            x, backward = sublayer(x, f'{i}.', op, ln)
            pullbacks.append(backward)
    z, final_back = norm(x, 'lnf')
    head = 'wte' if c['tieWeights'] else 'head'

    def backward(g):
        grads[head] += g.reshape(-1, c['vocabSize']).T @ z.reshape(-1, d)
        h = final_back(g @ params[head])
        for pullback in reversed(pullbacks):
            h = pullback(h)
        np.add.at(grads['wte'], ids, h)
        if bug != 'position-missing':
            grads['wpe'][:length] += h.sum(axis=0)
        return grads

    return z @ params[head].T, backward


def batch_loss_and_grads(config, params, tokens):
    logits, backward = forward(config, params, tokens[:, :-1])
    targets = tokens[:, :-1] if config.get('bug') == 'target-shift' else tokens[:, 1:]
    flat = logits.reshape(-1, logits.shape[-1])
    flat -= flat.max(axis=1, keepdims=True)
    prob = np.exp(flat)
    norm = prob.sum(axis=1, keepdims=True)
    index = np.arange(targets.size), targets.ravel()
    loss = float(np.mean(np.log(norm[:, 0]) - flat[index]))
    prob /= norm
    prob[index] -= 1
    return loss, backward(prob.reshape(logits.shape) / targets.size)


def lr_at(step, peak, warmup, total, minimum=0):
    if step < warmup:
        return peak * step / warmup
    fraction = min(1, (step-warmup)/(total-warmup))
    return minimum + .5*(peak-minimum)*(1+np.cos(np.pi*fraction))


def adamw(p, g, m, v, step, lr, c):
    b1, b2 = c['beta1'], c['beta2']
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g*g
    update = (m/(1-b1**step)) / (np.sqrt(v/(1-b2**step)) + c['eps'])
    return p*(1-lr*c['weightDecay']) - lr*update, m, v


def train(config):
    c = config
    bug = c.get('bug')
    rng = np.random.default_rng(c['seed'])
    params = init_params(c)

    def windows(text):
        ids = np.array([[ALPHABET.index(ch) for ch in line] for line in text.splitlines()])
        return ids[:, :c['contextLength']+1]

    data, validation, test = map(windows, (TRAIN, VALID, TEST))
    # A mistaken split includes validation in the training pool. Reserve TEST
    # for the clean audit, even when the reported validation score is tainted.
    if bug == 'train-val-leak':
        data = np.concatenate([data, validation])
    peak = c['lr'] * (10 if bug == 'lr-too-high' else 1)
    warmup = 0 if bug == 'no-warmup' else c['warmup']
    moments = {k: (0, 0) for k in params}
    accumulated = {k: 0 for k in params}
    losses = []
    diverged = None
    for t in range(1, c['steps']+1):
        batch = data[rng.integers(len(data), size=c['batchSize'])]
        loss, grads = batch_loss_and_grads(c, params, batch)
        if not np.isfinite(loss):
            diverged = t-1
            params = previous
            break
        losses.append(loss)
        rate = lr_at(t, peak, warmup, c['steps'])
        previous = params.copy()
        for key, grad in grads.items():
            if bug == 'zero-grad-missing':
                accumulated[key] += grad
                grad = accumulated[key]
            params[key], m, v = adamw(params[key], grad, *moments[key], t, rate, c)
            moments[key] = m, v

    # Evaluate the actual learned model, enforcing causal next-token scoring.
    audit = dict(c, bug=None) if bug in ('target-shift', 'causal-mask-missing') else c
    if bug == 'softmax-axis':
        # Normalizing over queries can leak future rows even with -inf above
        # the diagonal. Score only the final position of each true prefix.
        nll = []
        for t in range(1, test.shape[1]):
            scores = forward(c, params, test[:, :t])[0][:, -1]
            nll.append(np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(test)), test[:, t]])
        held = float(np.mean(nll))
    else:
        held, _ = batch_loss_and_grads(audit, params, test)
    reported = held
    if bug in ('causal-mask-missing', 'train-val-leak'):
        reported, _ = batch_loss_and_grads(c, params, validation if bug == 'train-val-leak' else test)
    return dict(losses=losses, divergedAtStep=diverged, heldOutLoss=held, reportedMetric=reported)
