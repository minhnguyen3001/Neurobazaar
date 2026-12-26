// Projection and sample inspector of templates/embedding.html
(function () {
    const { add, short, chart } = analysisCharts;
    const data = JSON.parse(document.getElementById('embedding-data').textContent);
    const { points, color } = data;
    const GRAY = '#8a9198';
    const INK = '#343a40';
    const WIDTH = 760;
    const HEIGHT = 620;
    const element = id => document.getElementById(id);

    // Each category has its own color and shape, so color is not the only signal. Shapes are drawn around (0, 0)
    const polygon = corners => `M${corners.map(corner => corner.join(' ')).join('L')}Z`;
    const cross = [[-2, -5], [2, -5], [2, -2], [5, -2], [5, 2], [2, 2], [2, 5], [-2, 5], [-2, 2], [-5, 2], [-5, -2], [-2, -2]];
    const star = Array.from({ length: 10 }, (_, i) => {
        const radius = i % 2 ? 2.6 : 6.2;
        return [radius * Math.sin(i * Math.PI / 5), -radius * Math.cos(i * Math.PI / 5)];
    });
    const CIRCLE = 'M-4 0A4 4 0 1 0 4 0A4 4 0 1 0 -4 0Z';
    const SQUARE = polygon([[-3.8, -3.8], [3.8, -3.8], [3.8, 3.8], [-3.8, 3.8]]);
    const STYLES = [
        ['#2a78d6', CIRCLE],
        ['#eb6834', polygon([[0, -5], [5, 4], [-5, 4]])],
        ['#00a585', SQUARE],
        ['#6a4ce2', polygon([[0, -5.6], [5.6, 0], [0, 5.6], [-5.6, 0]])],
        ['#d9363e', polygon(cross)],
        ['#d69200', polygon([[0, 5], [5, -4], [-5, -4]])],
        ['#008a17', polygon(cross.map(([x, y]) => [(x - y) * 0.707, (x + y) * 0.707]))],
        ['#e06a9f', polygon(star)],
        ['#7a4a21', polygon([[-6, -2], [6, -2], [6, 2], [-6, 2]])],
        [INK, polygon([[-2, -6], [2, -6], [2, 6], [-2, 6]])],
    ].map(([fill, d]) => ({ d, fill, 'fill-opacity': 0.8, stroke: '#fff', 'stroke-width': 0.8 }));
    const OTHER = { d: CIRCLE, fill: '#fff', 'fill-opacity': 0.6, stroke: GRAY, 'stroke-width': 1.5 };
    const MISSING = { ...OTHER, d: SQUARE };

    // Light to dark blue
    const LOW = [132, 185, 243];
    const HIGH = [14, 61, 126];
    const shade = share => `rgb(${LOW.map((low, i) => Math.round(low + share * (HIGH[i] - low))).join(' ')})`;

    function styleOf(i) {
        if (color.codes) {
            const code = color.codes[i];
            return code === null ? MISSING : STYLES[code < color.categories.length ? code : -1] || OTHER;
        }
        const value = color.values[i];
        if (value === null) return MISSING;
        // Halved, because the difference of two very large numbers overflows
        const [low, high] = color.range.map(end => end / 2);
        return { ...STYLES[0], fill: shade(high > low ? (value / 2 - low) / (high - low) : 0) };
    }

    function colorText(i) {
        if (color.values) return color.values[i] === null ? 'no finite number' : short(color.values[i], 6);
        const code = color.codes[i];
        return code === null ? 'missing' : code < color.categories.length ? color.categories[code].label : 'other value';
    }

    const nameOf = i => `Line ${data.lines[i]}${data.ids ? ` · ${data.ids[i]}` : ''}`;

    function legend() {
        element('color-name').textContent = `Color: ${color.name}`;
        const entry = (style, text) => {
            const span = document.createElement('span');
            add(add(span, 'svg', { width: 14, height: 14, viewBox: '-7 -7 14 14', 'aria-hidden': 'true' }), 'path', style);
            span.append(text);
            element('legend').append(span);
        };
        let missing;
        if (color.values) {
            missing = color.values.filter(value => value === null).length;
            const span = document.createElement('span');
            const bar = add(span, 'svg', { width: 160, height: 14, 'aria-hidden': 'true' });
            for (let i = 0; i < 40; i++) add(bar, 'rect', { x: i * 4, width: 4.5, height: 14, fill: shade(i / 39) });
            span.prepend(`${short(color.range[0], 6)} `);
            span.append(` ${short(color.range[1], 6)}`);
            element('legend').append(span);
        } else {
            missing = color.missing;
            color.categories.forEach(({ label, count }, i) => entry(STYLES[i], `${label} (${count})`));
            if (color.other.count) entry(OTHER, `Other: ${color.other.distinct} more values (${color.other.count})`);
        }
        if (missing) entry(MISSING, `${color.values ? 'No finite number' : 'Missing or unknown'} (${missing})`);
    }

    // The range of both axes, with the same number of units per pixel. The frame is that of analysisCharts.chart
    function ranges() {
        const ends = [0, 1].map(axis => {
            const values = points.map(point => point[axis]);
            return [Math.min(...values), Math.max(...values)];
        });
        const size = [WIDTH - 78, HEIGHT - 80];
        const unit = Math.max(...ends.map(([low, high], axis) => (high - low) / size[axis])) * 1.06;
        return ends.map(([low, high], axis) => {
            const middle = low + (high - low) / 2;
            return [middle - unit * size[axis] / 2, middle + unit * size[axis] / 2];
        });
    }

    legend();
    const [xRange, yRange] = ranges();
    const axisName = i => data.variance ? `PC${i + 1} (${(data.variance[i] * 100).toFixed(1)}% of the variance)` : `t-SNE ${i + 1}`;
    const { svg, x, y } = chart('projection', WIDTH, HEIGHT,
        `${data.variance ? 'PCA' : 't-SNE'} projection of ${points.length} samples`, xRange, yRange[1], axisName(0), axisName(1), yRange[0]);
    const places = points.map(([a, b]) => [x(a), y(b)]);
    const marks = places.map(([left, top], i) => {
        const mark = add(svg, 'path', { ...styleOf(i), transform: `translate(${left} ${top})` });
        add(mark, 'title', {}, `${nameOf(i)}\n${color.name}: ${colorText(i)}`);
        return mark;
    });
    const ring = add(svg, 'circle', { r: 10, fill: 'none', stroke: INK, 'stroke-width': 2.5, 'pointer-events': 'none' });

    function drawImage(i) {
        const { side, low, high, shades } = data.images;
        const image = add(element('image'), 'svg', { viewBox: `0 0 ${side} ${side}`, role: 'img', 'shape-rendering': 'crispEdges',
            'aria-label': `Image of the pixel columns, ${side} by ${side}` });
        add(image, 'rect', { width: side, height: side, fill: '#000' });
        [...atob(shades[i])].forEach((character, pixel) => {
            const level = character.charCodeAt(0);
            if (level) add(image, 'rect', { x: pixel % side, y: Math.floor(pixel / side), width: 1, height: 1, fill: `rgb(${level} ${level} ${level})` });
        });
        const note = document.createElement('p');
        note.className = 'small text-muted';
        note.textContent = `${side}×${side} image from the pixel columns. Black is ${short(low)}, white is ${short(high)}.`;
        element('image').append(note);
    }

    function select(i) {
        element('sample').value = i;
        element('previous').disabled = i === 0;
        element('next').disabled = i === points.length - 1;
        element('sample-name').textContent = `${nameOf(i)}. ${color.name}: ${colorText(i)}`;
        ring.setAttribute('cx', places[i][0]);
        ring.setAttribute('cy', places[i][1]);
        element('image').replaceChildren();
        if (data.images) drawImage(i);
        element('neighbors').replaceChildren(...data.neighbors[i].map((neighbor, rank) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'btn btn-link btn-sm p-0 text-break text-start link-dark';
            button.textContent = nameOf(neighbor);
            button.addEventListener('click', () => {
                select(neighbor);
                element('sample').focus();  // This button is gone now
            });
            const item = document.createElement('li');
            item.append(button, ` (${colorText(neighbor)}), distance ${short(data.distances[i][rank])}`);
            return item;
        }));
        element('values').replaceChildren(...data.columns.map((name, column) => {
            const row = document.createElement('tr');
            const head = document.createElement('th');
            head.scope = 'row';
            head.textContent = name;
            const cell = document.createElement('td');
            cell.textContent = data.rows[i][column] || '(empty)';
            row.append(head, cell);
            return row;
        }));
    }

    element('sample').append(...points.map((_, i) => new Option(nameOf(i), i)));
    element('sample').addEventListener('change', event => select(Number(event.target.value)));
    element('previous').addEventListener('click', () => select(Number(element('sample').value) - 1));
    element('next').addEventListener('click', () => select(Number(element('sample').value) + 1));
    // The mark that was clicked, or the nearest within 15 units, so small marks are easy to hit
    svg.addEventListener('click', event => {
        const clicked = marks.indexOf(event.target);
        if (clicked >= 0) return select(clicked);
        const { x: left, y: top } = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
        const distances = places.map(place => Math.hypot(place[0] - left, place[1] - top));
        const nearest = distances.indexOf(Math.min(...distances));
        if (distances[nearest] <= 15) select(nearest);
    });
    select(0);
})();
