// SVG helpers shared by the charts of templates/analysis.html, overview.html, compare.html and embedding.html
const analysisCharts = (function () {
    const BLUE = '#2a78d6';
    const ORANGE = '#eb6834';
    const short = (value, digits = 4) => {
        const rounded = Number(value.toPrecision(digits));
        return Math.abs(rounded) >= 1e6 ? rounded.toExponential() : String(rounded);
    };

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
    function chart(id, width, height, title, xRange, yMax, xLabel, yLabel, yMin = 0) {
        const box = { left: 62, right: width - 16, top: 34, bottom: height - 46 };
        const svg = add(document.getElementById(id), 'svg',
            { viewBox: `0 0 ${width} ${height}`, class: 'chart', role: 'img', 'aria-label': title });
        add(svg, 'title', {}, title);
        const x = value => box.left + (value - xRange[0]) / (xRange[1] - xRange[0]) * (box.right - box.left);
        const y = value => box.bottom - (value - yMin) / (yMax - yMin) * (box.bottom - box.top);
        for (const value of ticks(yMin, yMax)) {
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

    // Two groups over the same bins. The second is hatched, so they differ without color
    function densityChart(id, title, xLabel, edges, groups) {
        const { svg, x, y, box } = chart(id, 1100, 340, title, [edges[0], edges[edges.length - 1]],
            Math.max(...groups[0].density, ...groups[1].density) * 1.05, xLabel, 'Density (each group has area 1)');
        const pattern = add(add(svg, 'defs', {}), 'pattern',
            { id: `${id}-hatch`, width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' });
        add(pattern, 'rect', { width: 7, height: 7, fill: ORANGE, 'fill-opacity': 0.2 });
        add(pattern, 'rect', { width: 2.5, height: 7, fill: ORANGE });
        const styles = [
            { fill: BLUE, 'fill-opacity': 0.45, stroke: BLUE },
            { fill: `url(#${id}-hatch)`, stroke: ORANGE },
        ];
        const bar = i => ({ x: x(edges[i]) + 1, width: Math.max(x(edges[i + 1]) - x(edges[i]) - 2, 1) });
        groups.forEach((group, g) => {
            group.density.forEach((density, i) => {
                if (density) add(svg, 'rect', { ...bar(i), y: y(density), height: box.bottom - y(density), ...styles[g] });
            });
            add(svg, 'rect', { x: box.left + g * 270, y: 8, width: 20, height: 13, ...styles[g] });
            add(svg, 'text', { x: box.left + 27 + g * 270, y: 19 }, group.label);
        });
        // On top of the bars: one hover target per bin
        edges.slice(1).forEach((edge, i) => {
            const hit = add(svg, 'rect', { ...bar(i), y: box.top, height: box.bottom - box.top, class: 'hit' });
            add(hit, 'title', {}, [`${short(edges[i])} to ${short(edge)}`, ...groups.map(group =>
                `${group.name}: ${group.count[i]} samples, density ${short(group.density[i])}`)].join('\n'));
        });
        return { svg, x, box };
    }

    // Dashed line from (x1, y1) to (x2, y2), with its legend entry
    function referenceLine(svg, x, y, [x1, y1, x2, y2], label) {
        const dashed = { stroke: '#6c757d', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' };
        add(svg, 'line', { x1: x(x1), y1: y(y1), x2: x(x2), y2: y(y2), ...dashed });
        add(svg, 'line', { x1: 62, x2: 90, y1: 15, y2: 15, ...dashed });
        add(svg, 'text', { x: 97, y: 19 }, label);
    }

    function curveChart(id, title, xLabel, yLabel, path, reference, referenceLabel) {
        const { svg, x, y } = chart(id, 540, 420, title, [0, 1], 1, xLabel, yLabel);
        referenceLine(svg, x, y, reference, referenceLabel);
        add(svg, 'path', { d: path(x, y), fill: 'none', stroke: BLUE, 'stroke-width': 2, 'stroke-linejoin': 'round' });
        return { svg, x, y, xLabel, yLabel };
    }

    // tp and fp are the counts at each threshold, from nothing flagged to everything flagged
    function rocChart(id, title, tp, fp, referenceLabel) {
        const last = tp.length - 1;
        return curveChart(id, title, 'False positive rate', 'True positive rate',
            (x, y) => tp.map((_, i) => `${i ? 'L' : 'M'}${x(fp[i] / fp[last])} ${y(tp[i] / tp[last])}`).join(''),
            [0, 0, 1, 1], referenceLabel);
    }

    // Steps, because average precision does not interpolate. Precision is not defined at index 0
    function prChart(id, title, tp, fp, referenceLabel) {
        const last = tp.length - 1;
        const precision = i => tp[i] / (tp[i] + fp[i]);
        return curveChart(id, title, 'Recall (true positive rate)', 'Precision',
            (x, y) => `M${x(0)} ${y(precision(1))}` +
                tp.slice(1).map((count, i) => `V${y(precision(i + 1))}H${x(count / tp[last])}`).join(''),
            [0, precision(last), 1, precision(last)], referenceLabel);
    }

    return { BLUE, add, short, chart, densityChart, referenceLine, rocChart, prChart };
})();
