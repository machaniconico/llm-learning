"""Independent NumPy oracles and experiment configurations for the seven new labs."""
from collections import Counter
from math import ceil, erfc, sqrt
from statistics import NormalDist

import numpy as np

import real_training as rt


def graph(nodes, inputs):
    values, edges = [], []
    for node in nodes:
        op = node['op']
        a, b = node.get('a'), node.get('b')
        links = []
        if op == 'input':
            y = inputs[node['index']]
        elif op == 'const':
            y = node['value']
        elif op == 'add':
            y, links = values[a]+values[b], [(a, 1), (b, 1)]
        elif op == 'mul':
            y, links = values[a]*values[b], [(a, values[b]), (b, values[a])]
        elif op == 'tanh':
            y = np.tanh(values[a])
            links = [(a, 1-y*y)]
        elif op == 'relu':
            y, links = max(0, values[a]), [(a, float(values[a] > 0))]
        elif op == 'exp':
            y = np.exp(values[a])
            links = [(a, y)]
        elif op == 'pow':
            n = node['exponent']
            y, links = values[a]**n, [(a, n*values[a]**(n-1))]
        else:
            raise ValueError(op)
        edges.append(links)
        values.append(y)
    grads = np.zeros(len(nodes))
    grads[-1] = 1
    for i in reversed(range(len(nodes))):
        for j, weight in edges[i]:
            grads[j] += grads[i]*weight
    return dict(values=values, grads=grads)


def autograd(seed):
    rng = np.random.default_rng(seed)
    xy = [dict(op='input', index=i) for i in range(2)]
    nodes = xy + [dict(op='mul', a=0, b=1), dict(op='tanh', a=2),
                  dict(op='mul', a=0, b=0), dict(op='const', value=.25),
                  dict(op='mul', a=4, b=5), dict(op='add', a=3, b=6)]
    inputs = [1., -.5]
    visual = dict(nodes=nodes, output=len(nodes)-1, inputs=inputs)
    data = graph(nodes, inputs)
    names = ['x', 'y', 'xy', 'tanh', 'xx', 'quarter', 'scaled', 'sum']
    rows = [dict(id=name, value=v, grad=g)
            for name, v, g in zip(names, data['values'], data['grads'])]
    cases = []
    for i in range(20):
        inputs = rng.uniform(.2, .7, 2) * rng.choice([-1, 1], 2)
        op = rng.choice(['relu', 'tanh', 'exp'])
        pair = rng.choice(['add', 'mul'])
        ops = xy + [dict(op=pair, a=0, b=1), dict(op=op, a=2),
                    dict(op='pow', exponent=rng.integers(2, 5), a=rng.integers(2)),
                    dict(op='mul', a=2, b=4), dict(op='add', a=3, b=5)]
        cases.append(dict(id=f'graph-{i}', nodes=ops, inputs=inputs, output=len(ops)-1,
                          **graph(ops, inputs)))
    return dict(randomGraphs=cases, visual=visual, graph=rows)


def bpe(seed):
    rng = np.random.default_rng(seed)
    corpus = (rt.TRAIN + """
夜明けの空はまだ暗く、海と空の境目は見えません。波の音が聞こえます。
小さな船が港から出ていきます。風が吹くと、帆が大きくふくらみます。
朝の光が差すころ、空の色は赤から青に変わります。水面には白い鳥の影。
昼の海には雲が映ります。船は島を回り、昼過ぎに港へ戻ってきます。
夕方の海に赤い光の道ができました。赤い空に鳥の声が響きます。
夜には星が海に映ります。明日の朝もこの港から船が出ます。
""")

    def apply(ids, pair, rank):
        result = []
        i = 0
        while i < len(ids):
            if tuple(ids[i:i+2]) == pair:
                result.append(256+rank)
                i += 2
            else:
                result.append(ids[i])
                i += 1
        return result

    ids = list(corpus.encode())
    merges, curve = [], []
    for rank in range(201):
        if rank in (0, 10, 50, 100, 200):
            curve.append(dict(merges=rank, tokenCount=len(ids),
                              bytesPerToken=len(corpus.encode())/len(ids)))
        if rank < 200:
            counts = Counter(zip(ids, ids[1:]))
            pair = min(counts, key=lambda p: (-counts[p], p))
            ids = apply(ids, pair, rank)
            merges.append(pair)
    cases = []
    texts = ['', '風と空', 'a\u0301', '\U0001f600', 'sea, sky, sun.', corpus]
    for _ in range(50-len(texts)):
        i = rng.integers(len(corpus))
        texts.append(corpus[i:i+rng.integers(1, 36)])
    for i, text in enumerate(texts):
        ids = list(text.encode())
        for j, pair in enumerate(merges):
            ids = apply(ids, pair, j)
        cases.append(dict(id=f'encode-{i}', text=text, ids=ids))
    return dict(corpus=corpus, merges=merges, encodeCases=cases, curve=curve)


def record(key, config):
    count = sum(p.size for p in rt.init_params(config).values())
    return dict(id=key, config=config, steps=config['steps'], paramCount=count,
                **rt.train(config))


def tiny(seed, incremental=False):
    c = dict(vocabSize=17, dModel=8, dFF=32, contextLength=8, numHeads=2,
             numLayers=2, tieWeights=True, bias=True, seed=seed)
    dtype = np.float64 if incremental else np.float32
    params = {k: v.astype(dtype) for k, v in rt.init_params(c).items()}
    rng = np.random.default_rng(seed)
    ids = rng.integers(c['vocabSize'], size=(1 if incremental else 2, c['contextLength']))
    if incremental:
        logits = np.stack([rt.forward(c, params, ids[:, :i])[0][:, -1]
                           for i in range(1, ids.shape[1]+1)], axis=1)
    else:
        logits = rt.forward(c, params, ids)[0]
        assert logits.dtype == np.float32
    nested = {k: v for k, v in params.items() if '.' not in k}
    nested['blocks'] = [{k.split('.')[1]: v for k, v in params.items() if k.startswith(f'{i}.')}
                        for i in range(c['numLayers'])]
    return dict(config=c, params=nested, tokens=ids, logits=logits)


def gpt(seed):
    model = tiny(seed)
    c = model['config']
    rng = np.random.default_rng(seed)
    params = rt.init_params(c)
    losses = []
    for _ in range(20):
        batch = rng.integers(c['vocabSize'], size=(2, c['contextLength']+1))
        losses.append(rt.batch_loss_and_grads(c, params, batch)[0])
    runs = [record('baseline', rt.config(seed)),
            record('no-residual', dict(rt.config(seed), residual=False)),
            record('no-layernorm', dict(rt.config(seed), layerNorm=False)),
            record('post-ln', dict(rt.config(seed), postLn=True))]
    cases = []
    for i in range(6):
        cfg = dict(c, dModel=8+2*i, dFF=17+i, tieWeights=i%2 == 0, bias=i%3 != 0)
        sizes = {k: v.size for k, v in rt.init_params(cfg).items()}
        block = sum(v for k, v in sizes.items() if k.startswith('0.'))
        expected = dict(wte=sizes['wte'], wpe=sizes['wpe'], blockEach=block,
                        blocks=block*cfg['numLayers'], lmHead=sizes.get('head', 0),
                        lnF=sizes['lnf_g']+sizes['lnf_b'], total=sum(sizes.values()))
        cases.append(dict(config=cfg, expected=expected))
    return dict(paramCases=cases, tinyGpt=model, ablations=runs,
                initLoss=dict(config=c, batches=len(losses), losses=losses, mean=np.mean(losses)))


def training(seed):
    rng = np.random.default_rng(seed)
    adamw, schedule, clip = [], [], []
    for i in range(2):
        h = dict(lr=.003+i*.01, beta1=.9-i*.2, beta2=.999-i*.1,
                 eps=1e-8, weightDecay=.1+i*.05)
        start = rng.normal(size=6)
        grads = rng.normal(size=(10, len(start)))
        path = []
        p, m, v = start, 0, 0
        for t, g in enumerate(grads, 1):
            p, m, v = rt.adamw(p, g, m, v, t, h['lr'], h)
            path.append(p)
        adamw.append(dict(id=f'adam-{i}', hyper=h, params0=start, grads=grads, trajectory=path))
        warm, total, low = 10+2*i, 101+3*i, i*.001
        points = [dict(step=t, lr=rt.lr_at(t, h['lr'], warm, total, low))
                  for t in [0, warm//2, warm, (warm+total)//2, total]]
        schedule.append(dict(id=f'lr-{i}', warmupSteps=warm, totalSteps=total,
                             minLr=low, peakLr=h['lr'], points=points))
    for i, limit in enumerate([1., .05, 100.]):
        g = rng.normal(size=(3, 4))
        norm = np.linalg.norm(g)
        clip.append(dict(id=f'clip-{i}', grads=g, norm=norm, maxNorm=limit,
                         clipped=g*min(1, limit/norm)))
    c = dict(rt.config(seed), steps=65, lr=.08)
    baseline = record('baseline', c)
    cases = [dict(id=bug, bug=bug, defectKeys=[], record=record(bug, dict(c, bug=bug)))
             for bug in rt.BUGS]
    return dict(adamw=adamw, schedule=schedule, clip=clip,
                bugZoo=dict(baseline=baseline, cases=cases))


def sampling(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for temp in [1, .5, 2]:
        for k in [0, 4]:
            for p in [1, .8]:
                logits = rng.normal(size=7)
                if len(rows) == 2:
                    logits[:2] = logits.max()
                order = np.argsort(-logits, kind='stable')[:k or None]
                weights = np.exp((logits[order]-logits.max())/temp)
                weights /= weights.sum()
                if p < 1:
                    stop = np.searchsorted(np.cumsum(weights), p)+1
                    weights[stop:] = 0
                    weights /= weights.sum()
                probs = np.zeros_like(logits)
                probs[order] = weights
                rows.append(dict(id=f'sample-{len(rows)}', logits=logits, temperature=temp,
                                 topK=k, topP=p, probs=probs))
    return dict(sampling=rows, kvTrace=tiny(seed, incremental=True),
                counters=[dict(seqLen=n, withoutCache=sum(range(1, n+1)), withCache=n)
                          for n in [1, 4, 8, 100, 4096]])


def scaling(seed):
    calculator = []
    for i, n in enumerate([7e9, 125e6, 350e6, 1e9, 3e9, 8e9, 13e9, 30e9, 70e9, 100e9]):
        tokens = 20*n
        util = .4+.02*i
        peak = 312e12
        devices = 1024 if i == 0 else 2**(i+1)
        price = 2.5
        cfg = dict(params=n, tokens=tokens, peakFlopsPerGpu=peak, utilization=util,
                   gpuCount=devices, pricePerGpuHour=price, bytesPerParam=2)
        flops = 6*n*tokens
        hours = flops/(peak*util)/3600
        calculator.append(dict(id=f'budget-{i}', config=cfg, flops=flops, gpuHours=hours,
                               wallClockHours=hours/devices, costUsd=price*hours, weightBytes=2*n))
    points = []
    for d in [4, 8, 12, 16, 24, 32]:
        c = dict(rt.config(seed), dModel=d, dFF=2*d)
        rec = record(f'width-{d}', c)
        points.append(dict(id=rec['id'], params=rec['paramCount'], record=rec,
                           tokens=c['contextLength']*c['steps']*c['batchSize'],
                           heldOutLoss=rec['heldOutLoss']))
    x = np.log([p['params'] for p in points])
    y = np.log([p['heldOutLoss'] for p in points])
    slope, intercept = np.polyfit(x, y, 1)
    fit = dict(xColumn='params', yColumn='heldOutLoss', exponent=slope, intercept=intercept)
    return dict(calculator=calculator, scaling=dict(fit=fit, points=points))


def statistics(seed):
    rng = np.random.default_rng(seed)
    n = 500
    p = .8
    # Most questions have the same difficulty for both models. Draw a
    # second difficulty independently on a small fraction of the questions.
    difficulty = rng.random(n)
    other = np.where(rng.random(n) < .1, rng.random(n), difficulty)
    a, b = (difficulty < p).astype(int), (other < p+.03).astype(int)
    n01, n10 = np.sum(a < b), np.sum(a > b)
    stat = (n01-n10)**2/(n01+n10)
    pooled = (a.mean()+b.mean())/2
    z = (a.mean()-b.mean())/sqrt(pooled*(1-pooled)*2/n)
    paired = dict(n=n, a=a, b=b, accuracyA=a.mean(), accuracyB=b.mean(),
                  unpaired=dict(z=z, pValue=erfc(abs(z)/sqrt(2))),
                  paired=dict(n01=n01, n10=n10, statistic=stat, pValue=erfc(sqrt(stat/2))))
    q = NormalDist().inv_cdf
    power = []
    for rate, delta, alpha, target in [(.8, .02, .05, .8), (.5, .01, .05, .9),
                                       (.7, .03, .01, .8), (.9, .02, .1, .95)]:
        samples = ceil(2*rate*(1-rate)*(q(1-alpha/2)+q(target))**2/delta**2)
        power.append(dict(p=rate, delta=delta, alpha=alpha, power=target, perGroup=samples))
    rng = np.random.default_rng(seed)
    size, simulations, count = 200, 2000, 300
    rates = rng.binomial(size, p, size=(simulations, 1))/size
    # With binary outcomes, each resampled sum is exactly Binomial(n, sample mean).
    boot = rng.binomial(size, rates, size=(simulations, count))/size
    lower, upper = np.quantile(boot, [.025, .975], axis=1)
    coverage = np.mean((lower <= p) & (p <= upper))
    return dict(se=dict(p=p, n=n, value=sqrt(p*(1-p)/n)), paired=paired, power=power,
                normalQuantile=[dict(p=t, z=q(t)) for t in [.001, .025, .1, .5, .8, .975, .99]],
                bootstrap=dict(trueP=p, n=size, simulations=simulations, resamples=count,
                               confidence=.95, seed=seed, coverage=coverage))


def fixtures():
    for slug, seed, compute in [
        ('m1-autograd', 1, autograd), ('m2-bpe', 2, bpe),
        ('m4-transformer-gpt', 4, gpt), ('m5-training-bugzoo', 13, training),
        ('m6-sampling-kvcache', 6, sampling), ('m7-scaling-estimation', 7, scaling),
        ('m8-eval-statistics', 8, statistics),
    ]:
        yield slug, dict(schemaVersion=1, generator='scripts/generate-reference.py',
                         numpyVersion=np.__version__, seed=seed, **compute(seed))
