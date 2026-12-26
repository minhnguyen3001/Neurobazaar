// Curves of one class against the others in templates/analysis.html
(function () {
    const { rocChart, prChart } = analysisCharts;
    const data = JSON.parse(document.getElementById('curve-data').textContent);
    const of = `class ${data.name} by ${data.model}`;
    rocChart('class-roc', `ROC curve of ${of}, AUROC ${data.auroc.toFixed(4)}`, data.tp, data.fp, 'Random classifier');
    prChart('class-pr', `Precision-recall curve of ${of}, average precision ${data.average_precision.toFixed(4)}`,
        data.tp, data.fp, `Random classifier (class prevalence ${data.prevalence.toFixed(4)})`);
})();
