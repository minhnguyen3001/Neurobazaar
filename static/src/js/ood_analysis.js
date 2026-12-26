// Charts and threshold slider of templates/analysis.html
(function () {
    const { BLUE, add, short, chart, densityChart, referenceLine } = analysisCharts;
    const data = JSON.parse(document.getElementById('ood-data').textContent);
    const { threshold, tp, fp } = data.points;
    const last = tp.length - 1;
    const nOod = tp[last];
    const nId = fp[last];
    const INK = '#343a40';
    const symbol = data.inverted ? '≤' : '≥';
    const share = (part, whole) => whole ? (part / whole).toFixed(4) : 'not defined';

    function histogram() {
        const h = data.histogram;
        if (!h) {
            document.getElementById('histogram').textContent =
                'The scores span a range that cannot be divided into bins, so there is no histogram.';
            return () => {};
        }
        const low = h.edges[0];
        const high = h.edges[h.edges.length - 1];
        const { svg, x, box } = densityChart('histogram',
            `Histogram of ${data.method} for ${nId} ID and ${nOod} OOD samples`, data.method, h.edges, [
                { name: 'ID', label: `ID (in-distribution), solid, n = ${nId}`, count: h.id_count, density: h.id_density },
                { name: 'OOD', label: `OOD, hatched, n = ${nOod}`, count: h.ood_count, density: h.ood_density },
            ]);
        const line = add(svg, 'line', { y1: box.top - 4, y2: box.bottom, stroke: INK, 'stroke-width': 1.5,
            'stroke-dasharray': '6 4', 'pointer-events': 'none' });
        const label = add(svg, 'text', { y: box.top - 8 });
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
        referenceLine(svg, x, y, reference, referenceLabel);
        add(svg, 'path', { d: path(x, y), fill: 'none', stroke: BLUE, 'stroke-width': 2, 'stroke-linejoin': 'round' });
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
