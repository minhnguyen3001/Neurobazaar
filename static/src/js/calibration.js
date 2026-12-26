// Confidence charts of templates/analysis.html
(function () {
    const { BLUE, add, chart, densityChart, referenceLine } = analysisCharts;
    const { model, bins } = JSON.parse(document.getElementById('calibration-data').textContent);
    const filled = bins.filter(bin => bin.count);
    const range = bin => `Confidence ${bin.low.toFixed(3)} to ${bin.high.toFixed(3)}`;

    function reliability() {
        const { svg, x, y } = chart('reliability', 540, 420, `Reliability diagram of ${model}`, [0, 1], 1,
            'Mean confidence in the bin', 'Accuracy in the bin');
        referenceLine(svg, x, y, [0, 0, 1, 1], 'Perfect calibration');
        add(svg, 'circle', { cx: 262, cy: 15, r: 5, fill: BLUE });
        add(svg, 'text', { x: 273, y: 19 }, 'One bin, with its gap');
        for (const bin of filled) {
            const at = x(bin.confidence);
            add(svg, 'line', { x1: at, x2: at, y1: y(bin.confidence), y2: y(bin.accuracy), stroke: BLUE, 'stroke-width': 2 });
            const point = add(svg, 'circle', { cx: at, cy: y(bin.accuracy), r: 5, fill: BLUE, stroke: '#fff' });
            add(point, 'title', {}, `${range(bin)}\n${bin.count} samples\n` +
                `Mean confidence: ${bin.confidence.toFixed(4)}\nAccuracy: ${bin.accuracy.toFixed(4)}`);
        }
    }

    function sampleCounts() {
        const { svg, x, y, box } = chart('bin-counts', 540, 200, `Samples per confidence bin of ${model}`, [0, 1],
            Math.max(5, ...bins.map(bin => bin.count)) * 1.15, 'Confidence', 'Samples');
        const compact = new Intl.NumberFormat('en', { notation: 'compact' });
        for (const bin of filled) {
            const bar = add(svg, 'rect', { x: x(bin.low) + 1, width: x(bin.high) - x(bin.low) - 2,
                y: y(bin.count), height: box.bottom - y(bin.count), fill: BLUE });
            add(bar, 'title', {}, `${range(bin)}\n${bin.count} samples`);
            add(svg, 'text', { x: (x(bin.low) + x(bin.high)) / 2, y: y(bin.count) - 4, 'text-anchor': 'middle' },
                compact.format(bin.count));
        }
    }

    function distribution() {
        const group = (name, key, style) => {
            const count = bins.map(bin => bin[key]);
            const total = count.reduce((sum, value) => sum + value, 0);
            return { name, count, density: bins.map(bin => bin[`${key}_density`]), label: `${name}, ${style}, n = ${total}` };
        };
        densityChart('confidence-histogram', `Confidence of the correct and incorrect predictions of ${model}`, 'Confidence',
            [0, ...bins.map(bin => bin.high)], [group('Correct', 'correct', 'solid'), group('Incorrect', 'incorrect', 'hatched')]);
    }

    reliability();
    sampleCounts();
    distribution();
})();
