// Charts of templates/overview.html
(function () {
    const { BLUE, add, short, chart } = analysisCharts;
    const { column, scatter } = JSON.parse(document.getElementById('overview-data').textContent);
    const GRAY = '#6c757d';
    const plural = count => `${count} row${count === 1 ? '' : 's'}`;
    const cut = (text, length) => text.length > length ? `${text.slice(0, length - 1)}…` : text;

    function histogram() {
        const { name, edges, count, box: quartiles, whiskers, outliers } = column;
        const { svg, x, y, box } = chart('histogram', 1100, 340, cut(`Histogram of ${name}`, 200),
            [edges[0], edges[edges.length - 1]], Math.max(...count) * 1.05, cut(name, 100), 'Rows');
        count.forEach((rows, i) => {
            const bar = { x: x(edges[i]) + 1, width: x(edges[i + 1]) - x(edges[i]) - 2 };
            if (rows) add(svg, 'rect', { ...bar, y: y(rows), height: box.bottom - y(rows), fill: BLUE });
            const hit = add(svg, 'rect', { ...bar, y: box.top, height: box.bottom - box.top, class: 'hit' });
            add(hit, 'title', {}, `${short(edges[i], 6)} to ${short(edges[i + 1], 6)}\n${plural(rows)}`);
        });

        // Same width and scale as the histogram below it
        const plot = add(document.getElementById('box-plot'), 'svg',
            { viewBox: '0 0 1100 60', class: 'chart', role: 'img', 'aria-label': cut(`Box plot of ${name}`, 200) });
        const line = (x1, x2, y1, y2, width = 1.5) => add(plot, 'line', { x1, x2, y1, y2, stroke: '#343a40', 'stroke-width': width });
        const [q1, median, q3] = quartiles.map(x);
        const [low, high] = whiskers.map(x);
        line(low, q1, 30, 30);
        line(q3, high, 30, 30);
        line(low, low, 20, 40);
        line(high, high, 20, 40);
        add(plot, 'rect', { x: q1, y: 12, width: q3 - q1, height: 36, fill: BLUE, 'fill-opacity': 0.25, stroke: '#343a40' });
        line(median, median, 12, 48, 3);
        for (const value of outliers) {
            const point = add(plot, 'circle', { cx: x(value), cy: 30, r: 4, fill: '#fff', 'fill-opacity': 0.5, stroke: '#343a40' });
            add(point, 'title', {}, `Outlier candidate: ${short(value, 6)}`);
        }
    }

    function bars() {
        const rows = column.bars.map(({ value, count }) => ({ label: value, count, fill: BLUE }));
        if (column.other) {
            rows.push({ label: `Other (${column.other.distinct} values)`, count: column.other.count, fill: GRAY });
        }
        const height = rows.length * 28 + 8;
        const svg = add(document.getElementById('bars'), 'svg',
            { viewBox: `0 0 1100 ${height}`, class: 'chart', role: 'img', 'aria-label': cut(`Most frequent values of ${column.name}`, 200) });
        const largest = Math.max(...rows.map(row => row.count));
        rows.forEach(({ label, count, fill }, i) => {
            const top = i * 28 + 4;
            const width = Math.max(count / largest * 750, 1);
            const text = add(svg, 'text', { x: 250, y: top + 16, 'text-anchor': 'end' }, cut(label, 36));
            add(text, 'title', {}, cut(label, 1000));
            add(svg, 'rect', { x: 260, y: top, width, height: 22, fill });
            add(svg, 'text', { x: 268 + width, y: top + 16 }, String(count));
        });
    }

    function points() {
        const { svg, x, y, box } = chart('scatter', 1100, 480, cut(`Scatter plot of ${scatter.y} against ${scatter.x}`, 200),
            scatter.x_range, scatter.y_range[1], cut(scatter.x, 100), cut(scatter.y, 50), scatter.y_range[0]);
        add(svg, 'line', { x1: box.left, x2: box.right, y1: box.bottom, y2: box.bottom, stroke: GRAY });
        for (const [a, b] of scatter.points) {
            const point = add(svg, 'circle', { cx: x(a), cy: y(b), r: 3.5, fill: BLUE, 'fill-opacity': 0.5 });
            add(point, 'title', {}, `${cut(scatter.x, 50)}: ${short(a, 6)}\n${cut(scatter.y, 50)}: ${short(b, 6)}`);
        }
    }

    if (column) (column.bars ? bars : histogram)();
    if (scatter) points();
})();
