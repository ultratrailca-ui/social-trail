(() => {
  const btn = document.querySelector('.st-btn'), panel = document.getElementById('st-panel');
  const set = on => { btn.setAttribute('aria-expanded', on); panel.hidden = !on; };
  btn.addEventListener('click', () => set(panel.hidden));
  document.addEventListener('click', e => { if (!e.target.closest('.st-nav')) set(false); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !panel.hidden) { set(false); btn.focus(); } });
})();
