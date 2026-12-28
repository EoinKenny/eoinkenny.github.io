/* One chart, four cutoff choices. The independent result is visible without JS. */
(() => {
  const rules = document.querySelector('#figure-performance .rules');
  if (!rules) return;
  const buttons = [...rules.querySelectorAll('button')];
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const choice of buttons) {
        const panel = document.getElementById(choice.getAttribute('aria-controls'));
        choice.setAttribute('aria-pressed', String(choice === button));
        panel.hidden = choice !== button;
      }
    });
  }
  rules.hidden = false;
})();
