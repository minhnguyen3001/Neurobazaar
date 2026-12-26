// Chart of templates/compare.html
(function () {
    const data = JSON.parse(document.getElementById('compare-data').textContent);
    const cut = (text, length) => text.length > length ? `${text.slice(0, length - 1)}…` : text;
    const group = (side, label) =>
        ({ name: label, label, count: data[`${side}_count`], density: data[`${side}_density`] });

    analysisCharts.densityChart('histogram', cut(`Distribution of ${data.name} in both files`, 200), cut(data.name, 100),
        data.edges, [group('reference', 'Reference'), group('current', 'Current')]);
})();
