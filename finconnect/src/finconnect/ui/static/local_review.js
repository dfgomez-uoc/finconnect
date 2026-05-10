(function () {
  const querySelect = document.getElementById("query-id");
  const queryText = document.getElementById("query-text");
  const portfolioPicker = document.getElementById("portfolio-picker");

  let queryControl = null;
  let portfolioControl = null;

  if (querySelect && window.TomSelect) {
    queryControl = new window.TomSelect(querySelect, {
      create: false,
      sortField: {
        field: "text",
        direction: "asc",
      },
    });
  }

  if (portfolioPicker && window.TomSelect) {
    portfolioControl = new window.TomSelect(portfolioPicker, {
      create: false,
      plugins: ["remove_button"],
      persist: false,
      hidePlaceholder: true,
      closeAfterSelect: true,
      searchField: ["text"],
      render: {
        option: function (data, escape) {
          return (
            '<div class="portfolio-option">' +
            "<strong>" +
            escape(data.text) +
            "</strong>" +
            '<span class="muted">' +
            escape(data.value) +
            "</span>" +
            "</div>"
          );
        },
      },
    });
  }

  function syncPresetFields() {
    if (!querySelect || !queryText) {
      return;
    }

    const option = querySelect.options[querySelect.selectedIndex];
    if (!option || !option.value) {
      return;
    }

    queryText.value = option.dataset.queryText || "";

    if (!portfolioControl) {
      return;
    }

    const qids = (option.dataset.portfolioQids || "")
      .split(",")
      .map(function (value) {
        return value.trim();
      })
      .filter(Boolean);

    portfolioControl.clear(true);
    portfolioControl.setValue(qids, true);
  }

  if (querySelect) {
    querySelect.addEventListener("change", syncPresetFields);
  }

  // --- Loading overlay on submit ---
  const queryForm = document.querySelector(".query-form");
  const runButton = document.getElementById("run-button");
  const overlay = document.getElementById("loading-overlay");
  if (queryForm) {
    queryForm.addEventListener("submit", function () {
      if (runButton) {
        runButton.classList.add("is-loading");
        // Defer disabling so the submit event finishes serializing form data first.
        setTimeout(function () {
          runButton.disabled = true;
        }, 0);
      }
      if (overlay) {
        overlay.classList.add("is-visible");
        overlay.setAttribute("aria-hidden", "false");
      }
    });
  }
  // If user navigates back via bfcache, hide overlay again.
  window.addEventListener("pageshow", function () {
    if (overlay) {
      overlay.classList.remove("is-visible");
      overlay.setAttribute("aria-hidden", "true");
    }
    if (runButton) {
      runButton.classList.remove("is-loading");
      runButton.disabled = false;
    }
  });

  // --- Summary clamp + expand toggle ---
  const summaries = document.querySelectorAll(".result-summary[data-clampable]");
  summaries.forEach(function (el) {
    // Defer measurement so layout is stable.
    requestAnimationFrame(function () {
      const isOverflowing = el.scrollHeight - el.clientHeight > 4;
      if (!isOverflowing) {
        return;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "summary-toggle";
      btn.textContent = "Ver más";
      btn.addEventListener("click", function () {
        const expanded = el.classList.toggle("is-expanded");
        btn.classList.toggle("is-open", expanded);
        btn.textContent = expanded ? "Ver menos" : "Ver más";
      });
      el.insertAdjacentElement("afterend", btn);
    });
  });

  const graphContainer = document.getElementById("graph-network");
  const graphPayload = document.getElementById("graph-data");
  if (!graphContainer || !graphPayload || !window.vis) {
    return;
  }

  let payload;
  try {
    payload = JSON.parse(graphPayload.textContent || "{}");
  } catch (error) {
    graphContainer.innerHTML =
      '<div class="empty-state">No se ha podido leer el payload de expansion del grafo.</div>';
    return;
  }

  if (!Array.isArray(payload.nodes) || payload.nodes.length === 0) {
    graphContainer.innerHTML =
      '<div class="empty-state">No hay expansion visible para esta ejecucion. Esto suele significar que no se resolvieron seeds o que la consulta no encontro vecinos utiles con los parametros actuales.</div>';
    return;
  }

  const network = new window.vis.Network(
    graphContainer,
    {
      nodes: new window.vis.DataSet(payload.nodes),
      edges: new window.vis.DataSet(payload.edges || []),
    },
    {
      autoResize: true,
      interaction: {
        hover: true,
        navigationButtons: false,
        keyboard: true,
      },
      nodes: {
        borderWidth: 2,
        font: {
          face: "Avenir Next",
          size: 16,
          color: "#000078",
        },
      },
      edges: {
        arrows: {
          to: {
            enabled: true,
            scaleFactor: 0.65,
          },
        },
        font: {
          face: "Avenir Next",
          size: 11,
          color: "#000078",
          align: "middle",
          strokeWidth: 4,
          strokeColor: "#ffffff",
        },
        smooth: {
          type: "dynamic",
        },
      },
      physics: {
        barnesHut: {
          gravitationalConstant: -12000,
          centralGravity: 0.14,
          springLength: 210,
          springConstant: 0.035,
          avoidOverlap: 0.6,
        },
        stabilization: {
          iterations: 320,
        },
      },
    }
  );

  network.once("stabilizationIterationsDone", function () {
    network.fit({
      animation: {
        duration: 450,
        easingFunction: "easeInOutQuad",
      },
    });
  });
})();
