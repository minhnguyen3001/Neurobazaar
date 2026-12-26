// Charts and threshold slider of templates/analysis.html
(function () {
    const data = JSON.parse(document.getElementById('ood-data').textContent);
    const { threshold, tp, fp } = data.points;
    const last = tp.length - 1;
    const nOod = tp[last];
    const nId = fp[last];
    const ID_COLOR = '#2a78d6';
    const OOD_COLOR = '#eb6834';
    const INK = '#343a40';
    const symbol = data.inverted ? '≤' : '≥';
    const short = (value, digits = 4) => {
        const rounded = Number(value.toPrecision(digits));
        return Math.abs(rounded) >= 1e6 ? rounded.toExponential() : String(rounded);
    };
    const share = (part, whole) => whole ? (part / whole).toFixed(4) : 'not defined';

    function add(parent, tag, attributes, text) {
        const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
        for (const name in attributes) node.setAttribute(name, attributes[name]);
        if (text !== undefined) node.textContent = text;
        parent.appendChild(node);
        return node;
    }

    // Round numbers between low and high, about five of them
    function ticks(low, high) {
        const rough = (high - low) / 5;
        const power = 10 ** Math.floor(Math.log10(rough));
        const step = [1, 2, 5, 10].find(factor => factor * power >= rough * 0.999) * power;
        const values = [];
        for (let i = Math.ceil(low / step - 1e-9); i <= high / step + 1e-9; i++) values.push(i * step);
        return values;
    }

    // Draws the frame, grid and axis labels, and returns the SVG with its two scales
    function chart(id, width, height, title, xRange, yMax, xLabel, yLabel) {
        const box = { left: 62, right: width - 16, top: 34, bottom: height - 46 };
        const svg = add(document.getElementById(id), 'svg',
            { viewBox: `0 0 ${width} ${height}`, class: 'chart', role: 'img', 'aria-label': title });
        add(svg, 'title', {}, title);
        const x = value => box.left + (value - xRange[0]) / (xRange[1] - xRange[0]) * (box.right - box.left);
        const y = value => box.bottom - value / yMax * (box.bottom - box.top);
        for (const value of ticks(0, yMax)) {
            add(svg, 'line', { x1: box.left, x2: box.right, y1: y(value), y2: y(value), stroke: value ? '#dee2e6' : '#6c757d' });
            add(svg, 'text', { x: box.left - 8, y: y(value) + 4, 'text-anchor': 'end' }, short(value, 10));
        }
        for (const value of ticks(...xRange)) {
            add(svg, 'text', { x: x(value), y: box.bottom + 18, 'text-anchor': 'middle' }, short(value, 10));
        }
        add(svg, 'text', { x: (box.left + box.right) / 2, y: height - 8, 'text-anchor': 'middle' }, xLabel);
        const middle = (box.top + box.bottom) / 2;
        add(svg, 'text', { x: 14, y: middle, 'text-anchor': 'middle', transform: `rotate(-90 14 ${middle})` }, yLabel);
        return { svg, x, y, box };
    }

    function histogram() {
        const h = data.histogram;
        if (!h) {
            document.getElementById('histogram').textContent =
                'The scores span a range that cannot be divided into bins, so there is no histogram.';
            return () => {};
        }
        const low = h.edges[0];
        const high = h.edges[h.edges.length - 1];
        const { svg, x, y, box } = chart('histogram', 1100, 340,
            `Histogram of ${data.method} for ${nId} ID and ${nOod} OOD samples`, [low, high],
            Math.max(...h.id_density, ...h.ood_density) * 1.05, data.method,
            'Density (each class has area 1)');

        // OOD bars are hatched, so the classes differ without color
        const pattern = add(add(svg, 'defs', {}), 'pattern',
            { id: 'hatch', width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
        add(pattern, 'rect', { width: 7, height: 7, fill: OOD_COLOR, 'fill-opacity': 0.2 });
        add(pattern, 'rect', { width: 2.5, height: 7, fill: OOD_COLOR });
        const styles = {
            id: { fill: ID_COLOR, 'fill-opacity': 0.45, stroke: ID_COLOR },
            ood: { fill: 'url(#hatch)', stroke: OOD_COLOR },
        };
        const bar = i => ({ x: x(h.edges[i]) + 1, width: Math.max(x(h.edges[i + 1]) - x(h.edges[i]) - 2, 1) });
        for (const name of ['id', 'ood']) {
            h[name + '_density'].forEach((density, i) => {
                if (density) add(svg, 'rect', { ...bar(i), y: y(density), height: box.bottom - y(density), ...styles[name] });
            });
        }
        [['id', `ID (in-distribution), solid, n = ${nId}`], ['ood', `OOD, hatched, n = ${nOod}`]].forEach(([name, label], i) => {
            add(svg, 'rect', { x: box.left + i * 270, y: 8, width: 20, height: 13, ...styles[name] });
            add(svg, 'text', { x: box.left + 27 + i * 270, y: 19 }, label);
        });

        const line = add(svg, 'line', { y1: box.top - 4, y2: box.bottom, stroke: INK, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' });
        const label = add(svg, 'text', { y: box.top - 8 });
        // On top of the bars: one hover target per bin
        h.id_count.forEach((count, i) => {
            const hit = add(svg, 'rect', { ...bar(i), y: box.top, height: box.bottom - box.top, class: 'hit' });
            add(hit, 'title', {}, `${short(h.edges[i])} to ${short(h.edges[i + 1])}\n` +
                `ID: ${count} samples, density ${short(h.id_density[i])}\n` +
                `OOD: ${h.ood_count[i]} samples, density ${short(h.ood_density[i])}`);
        });
        return index => {
            // Nothing is flagged at index 0: the threshold is past the most OOD-like score
            const value = index ? threshold[index] : (data.inverted ? low : high);
            line.setAttribute('x1', x(value));
            line.setAttribute('x2', x(value));
            const atRight = x(value) > (box.left + box.right) / 2;
            label.setAttribute('x', x(value));
            label.setAttribute('text-anchor', atRight ? 'end' : 'start');
            label.textContent = data.inverted ? '← flagged | threshold' : 'threshold | flagged →';
        };
    }

    function curve(id, title, xLabel, yLabel, path, reference, referenceLabel, position) {
        const { svg, x, y } = chart(id, 540, 420, title, [0, 1], 1, xLabel, yLabel);
        const [x1, y1, x2, y2] = reference;
        const dashed = { stroke: '#6c757d', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' };
        add(svg, 'line', { x1: x(x1), y1: y(y1), x2: x(x2), y2: y(y2), ...dashed });
        add(svg, 'line', { x1: 62, x2: 90, y1: 15, y2: 15, ...dashed });
        add(svg, 'text', { x: 97, y: 19 }, referenceLabel);
        add(svg, 'path', { d: path(x, y), fill: 'none', stroke: ID_COLOR, 'stroke-width': 2, 'stroke-linejoin': 'round' });
        const marker = add(svg, 'circle', { r: 6, fill: INK, stroke: '#fff', 'stroke-width': 2 });
        const markerTitle = add(marker, 'title', {});
        return index => {
            const point = position(index);
            marker.setAttribute('visibility', point ? 'visible' : 'hidden');
            if (!point) return;
            marker.setAttribute('cx', x(point[0]));
            marker.setAttribute('cy', y(point[1]));
            markerTitle.textContent = `${xLabel}: ${point[0].toFixed(4)}\n${yLabel}: ${point[1].toFixed(4)}`;
        };
    }

    const precision = i => tp[i] / (tp[i] + fp[i]);
    const prevalence = nOod / (nOod + nId);
    const updates = [
        histogram(),
        curve('roc', `ROC curve of ${data.method}`, 'False positive rate', 'True positive rate',
            (x, y) => tp.map((_, i) => `${i ? 'L' : 'M'}${x(fp[i] / nId)} ${y(tp[i] / nOod)}`).join(''),
            [0, 0, 1, 1], 'Random detector', i => [fp[i] / nId, tp[i] / nOod]),
        // Steps, because average precision does not interpolate. Precision is not defined at index 0.
        curve('pr', `Precision-recall curve of ${data.method}`, 'Recall (true positive rate)', 'Precision',
            (x, y) => `M${x(0)} ${y(precision(1))}` +
                tp.slice(1).map((count, i) => `V${y(precision(i + 1))}H${x(count / nOod)}`).join(''),
            [0, prevalence, 1, prevalence], `Random detector (OOD prevalence ${prevalence.toFixed(4)})`,
            i => i ? [tp[i] / nOod, precision(i)] : null),
    ];

    const slider = document.getElementById('threshold');
    // Points run from the strictest threshold down; the slider follows the histogram's axis
    const toIndex = position => data.inverted ? position : last - position;
    const show = (id, text) => { document.getElementById(id).textContent = text; };

    function update() {
        const i = toIndex(Number(slider.value));
        const rule = i ? `score ${symbol} ${threshold[i]}`
            : `score is ${data.inverted ? 'below the lowest' : 'above the highest'} score (nothing is flagged)`;
        show('rule', rule);
        slider.setAttribute('aria-valuetext', rule);
        show('tp', tp[i]);
        show('fn', nOod - tp[i]);
        show('fp', fp[i]);
        show('tn', nId - fp[i]);
        show('tpr', share(tp[i], nOod));
        show('fpr', share(fp[i], nId));
        show('precision', share(tp[i], tp[i] + fp[i]));
        updates.forEach(draw => draw(i));
    }

    slider.max = last;
    slider.value = toIndex(data.start);
    slider.addEventListener('input', update);
    update();
})();
