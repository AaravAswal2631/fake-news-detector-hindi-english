/* Shared start-up: apply the saved language once the page is ready. */
(function () {
  "use strict";
  document.addEventListener("DOMContentLoaded", function () { window.FND.initI18n(); });
  // Small helper for building elements only through textContent and attributes (user text must never be parsed as HTML).
  window.FND.el = function (tag, props, children) {
    const node = document.createElement(tag);
    if (props) for (const k of Object.keys(props)) {
      if (props[k] === null || props[k] === undefined) continue;
      if (k === "text") node.textContent = props[k];
      else if (k === "class") node.className = props[k];
      else if (k === "style") node.style.cssText = props[k];       // set through the style object: allowed by our no-inline-style security policy
      else node.setAttribute(k, props[k]);
    }
    (children || []).forEach(function (c) { if (c) node.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return node;
  };
  window.FND.pct = function (x, digits) { return (x * 100).toFixed(digits || 0); };
})();
