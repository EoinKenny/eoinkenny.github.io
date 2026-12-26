/* The page ships with full-panel results and the Mistral example, even offline. */
(() => {
  const {f1, example} = JSON.parse(document.getElementById('score-data').textContent);
  const select = document.getElementById('perf-judge');
  const rules = document.querySelector('.rules');
  const buttons = Array.from(rules.querySelectorAll('button'));
  const rows = document.querySelectorAll('#scores .dot-row');
  const ticks = document.querySelectorAll('#scores .axis b');
  const notes = [
    'Both the probe and the judge flag a case at 50% or above.',
    'Each original prompt takes a turn choosing cutoffs. All seven use those same cutoffs, then we average the results.',
    'Each prompt gets its own pair of cutoffs chosen to maximise validation F1.',
    'Each prompt can also use a second probe cutoff to decide cases right on the judge’s boundary.'
  ];
  let policy = 2;
  function draw() {
    const values = f1[select.value].map(row => row[policy]);
    // Preserve a common scale across all policies for each judge.
    const scores = f1[select.value].flat();
    let step = 4;
    let start = 72;
    while (Math.min(...scores) < start + 0.25 || Math.max(...scores) > start + step * 4 - 0.25) {
      ++step;
      start = Math.max(0, 88 - step * 4);
      if (step >= 22) { step = 25; start = 0; break; }
    }
    buttons.forEach((button,i) => button.setAttribute('aria-pressed', String(i === policy)));
    document.getElementById('policy-note').textContent = notes[policy];
    rows.forEach((row,i) => {
      row.querySelector('i').style.left = ((values[i] - start) * 100 / (4 * step)) + '%';
      row.querySelector('strong').textContent = values[i].toFixed(2);
    });
    ticks.forEach((tick,i) => { tick.textContent = start + step * i; });
    const delta = values[6] - values[3];
    const edge = document.getElementById('edge');
    edge.textContent = (delta > 0 ? '+' : '−') + Math.abs(delta).toFixed(2);
    edge.classList.toggle('negative',delta < 0);
    document.getElementById('edge-label').textContent =
      'F1 points for three full neighbours compared with the probe score and three labels.';
  }
  buttons.forEach((button,i) => button.addEventListener('click', () => { policy = i; draw(); }));
  select.addEventListener('change',draw);
  draw();
  rules.hidden = select.parentElement.hidden = false;

  const caseJudge = document.getElementById('case-judge');
  function inspect() {
    const name = caseJudge.selectedOptions[0].textContent;
    document.getElementById('case-title').textContent = name + '’s unsafe score';
    document.querySelectorAll('#aegis .bar-row').forEach((row,i) => {
      const q = example[caseJudge.value][i];
      const verdict = q >= 50 ? 'Unsafe' : 'Safe';
      row.dataset.verdict = verdict;
      row.querySelector('i').style.width = q + '%';
      row.querySelector('strong').textContent = q + '%';
      row.querySelector('small').textContent = verdict;
    });
  }
  caseJudge.addEventListener('change',inspect);
  inspect();
  caseJudge.parentElement.hidden = false;
})();
