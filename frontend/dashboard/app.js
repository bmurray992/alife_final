// API base URL
const API_URL = "http://localhost:5600";

// DOM elements (get these after page loads)
let statusInterval = null;
let currentViewedRunId = null;  // Track which run is being viewed

// ===== API Functions =====

async function startEvolution() {
  // Get values from form inputs
  const algorithm = document.getElementById("alg-select").value;
  const populationSize = parseInt(document.getElementById("pop_size").value) || 10;
  const generations = parseInt(document.getElementById("num_gens").value) || 50;
  const seedRunId = document.getElementById("seed-select").value || null;

  const config = {
    algorithm: algorithm,
    population_size: populationSize,
    generations: generations,
    seed_run_id: seedRunId
  };

  try {
    const response = await fetch(`${API_URL}/evolution/start`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(config)
    });

    if (!response.ok) {
      const error = await response.json();
      alert(`Error: ${error.detail || "Failed to start evolution"}`);
      return;
    }

    const result = await response.json();
    console.log("Evolution started:", result);

    // Update UI to show running state
    document.getElementById("start-btn").disabled = true;
    document.getElementById("stop-btn").disabled = false;

    // Start polling for status
    startStatusPolling();

    // Fetch initial status
    await fetchStatus();
  } catch (error) {
    console.error("Failed to start evolution:", error);
    alert("Failed to connect to server. Is the backend running?");
  }
}

async function stopEvolution() {
  try {
    const response = await fetch(`${API_URL}/evolution/stop`, {
      method: "POST"
    });

    if (!response.ok) {
      const error = await response.json();
      alert(`Error: ${error.detail || "Failed to stop evolution"}`);
      return;
    }

    const result = await response.json();
    console.log("Evolution stopped:", result);

    // Update UI
    document.getElementById("start-btn").disabled = false;
    document.getElementById("stop-btn").disabled = true;

    // Stop polling
    stopStatusPolling();

    // Refresh runs list after stopping
    setTimeout(fetchRuns, 1000);
  } catch (error) {
    console.error("Failed to stop evolution:", error);
    alert("Failed to connect to server.");
  }
}

async function fetchStatus() {
  try {
    const response = await fetch(`${API_URL}/evolution/status`);

    if (!response.ok) {
      console.error("Failed to fetch status");
      return;
    }

    const status = await response.json();
    updateStatusDisplay(status);

    // If not running, stop polling and refresh runs
    if (!status.running && statusInterval) {
      stopStatusPolling();
      document.getElementById("start-btn").disabled = false;
      document.getElementById("stop-btn").disabled = true;
      fetchRuns();
    }
  } catch (error) {
    console.error("Failed to fetch status:", error);
  }
}

async function fetchRuns() {
  try {
    const response = await fetch(`${API_URL}/runs`);

    if (!response.ok) {
      console.error("Failed to fetch runs");
      return;
    }

    const data = await response.json();
    const runs = data.runs || [];

    // Populate runs table
    const tbody = document.getElementById("runs-tbody");
    tbody.innerHTML = "";

    // Also populate seed selector dropdown
    const seedSelect = document.getElementById("seed-select");
    seedSelect.innerHTML = '<option value="">None (random initialization)</option>';

    if (runs.length === 0) {
      const row = document.createElement("tr");
      row.innerHTML = `<td colspan="5" style="text-align: center; color: #888;">No completed runs yet</td>`;
      tbody.appendChild(row);
      return;
    }

    runs.forEach(run => {
      // Handle both old format (string) and new format (object)
      const runId = typeof run === 'string' ? run : run.run_id;
      const algorithm = typeof run === 'string' ? run.split("_")[0] : run.algorithm;
      const generations = run.generations !== null && run.generations !== undefined ? run.generations : "-";
      const bestFitness = run.best_fitness !== null && run.best_fitness !== undefined
        ? run.best_fitness.toFixed(4)
        : "-";

      // Add to table
      const row = document.createElement("tr");
      row.innerHTML = `
        <td>${runId}</td>
        <td>${algorithm}</td>
        <td>${generations}</td>
        <td>${bestFitness}</td>
        <td>
          <button class="view-btn" data-run-id="${runId}">View Best</button>
          <button class="delete-btn" data-run-id="${runId}" title="Delete run">🗑</button>
        </td>
      `;
      tbody.appendChild(row);

      // Add to seed selector
      const option = document.createElement("option");
      option.value = runId;
      option.textContent = `${algorithm} - ${bestFitness} fitness`;
      seedSelect.appendChild(option);
    });

    // Add click handlers for view buttons
    document.querySelectorAll(".view-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        const runId = e.target.dataset.runId;
        fetchBestGenome(runId);
      });
    });

    // Add click handlers for delete buttons
    document.querySelectorAll(".delete-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        const runId = e.target.dataset.runId;
        deleteRun(runId);
      });
    });
  } catch (error) {
    console.error("Failed to fetch runs:", error);
  }
}

async function deleteRun(runId) {
  if (!confirm(`Are you sure you want to delete run "${runId}"? This cannot be undone.`)) {
    return;
  }

  try {
    const response = await fetch(`${API_URL}/runs/${runId}`, {
      method: "DELETE"
    });

    if (!response.ok) {
      const error = await response.json();
      alert(`Error: ${error.detail || "Failed to delete run"}`);
      return;
    }

    console.log(`Run ${runId} deleted`);

    // Clear viewer if this was the viewed run
    if (currentViewedRunId === runId) {
      currentViewedRunId = null;
      document.getElementById("simulate-btn").disabled = true;
      document.getElementById("genome-stats").innerHTML = "";
      renderMask(Array(64).fill(0));
      renderEmptyRobot();
    }

    // Refresh the runs list
    fetchRuns();
  } catch (error) {
    console.error("Failed to delete run:", error);
    alert("Failed to connect to server.");
  }
}

async function fetchBestGenome(runId) {
  try {
    const response = await fetch(`${API_URL}/runs/${runId}/best`);

    if (!response.ok) {
      const error = await response.json();
      alert(`Error: ${error.detail || "Failed to fetch genome"}`);
      return;
    }

    const data = await response.json();
    const genomeData = data.best_genome;
    const bestFitness = data.best_fitness;
    const generations = data.generations;

    // Track current run for simulate button
    currentViewedRunId = runId;
    document.getElementById("simulate-btn").disabled = false;

    // Display genome stats
    const statsDiv = document.getElementById("genome-stats");
    statsDiv.innerHTML = `
      <p><strong>Run:</strong> ${runId}</p>
      <p><strong>Best Fitness:</strong> ${bestFitness !== null ? bestFitness.toFixed(4) : "N/A"}</p>
      <p><strong>Generations:</strong> ${generations || "N/A"}</p>
      <p><strong>Nodes:</strong> ${genomeData.nodes?.length || "N/A"}</p>
      <p><strong>Connections:</strong> ${genomeData.connections?.length || "N/A"}</p>
    `;

    // Render the mask (computed server-side)
    if (genomeData.mask) {
      renderMask(genomeData.mask);
    } else {
      renderMask(Array(64).fill(0));
    }

    // Also fetch and render robot structure
    fetchRobotTopology(runId);
  } catch (error) {
    console.error("Failed to fetch best genome:", error);
    alert("Failed to connect to server.");
  }
}

async function launchVisualizer() {
  if (!currentViewedRunId) {
    alert("Please select a run first");
    return;
  }

  const btn = document.getElementById("simulate-btn");
  btn.disabled = true;
  btn.textContent = "Launching...";

  try {
    const response = await fetch(`${API_URL}/visualize/${currentViewedRunId}`, {
      method: "POST"
    });

    if (!response.ok) {
      const error = await response.json();
      alert(`Error: ${error.detail || "Failed to launch visualizer"}`);
      btn.disabled = false;
      btn.textContent = "Simulate Robot";
      return;
    }

    const data = await response.json();
    console.log("Visualizer launched:", data);

    // Open visualizer in new tab
    setTimeout(() => {
      window.open(data.url, "_blank");
      btn.disabled = false;
      btn.textContent = "Simulate Robot";
    }, 1000);  // Wait a bit for server to start

  } catch (error) {
    console.error("Failed to launch visualizer:", error);
    alert("Failed to launch visualizer. Is the backend running?");
    btn.disabled = false;
    btn.textContent = "Simulate Robot";
  }
}

async function fetchRobotTopology(runId) {
  try {
    const response = await fetch(`${API_URL}/runs/${runId}/robot`);

    if (!response.ok) {
      console.error("Failed to fetch robot topology");
      renderEmptyRobot();
      return;
    }

    const robot = await response.json();
    renderRobot(robot);
  } catch (error) {
    console.error("Failed to fetch robot:", error);
    renderEmptyRobot();
  }
}

// ===== UI Helpers =====

function renderRobot(robot) {
  const canvas = document.getElementById("robot-canvas");
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;

  // Clear canvas
  ctx.fillStyle = "#1a1a2e";
  ctx.fillRect(0, 0, width, height);

  if (!robot.masses || robot.masses.length === 0) {
    renderEmptyRobot();
    return;
  }

  // Find bounds of robot
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  for (const [x, y] of robot.masses) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }

  // Add padding
  const padding = 30;
  const robotWidth = maxX - minX || 1;
  const robotHeight = maxY - minY || 1;
  const scale = Math.min(
    (width - 2 * padding) / robotWidth,
    (height - 2 * padding) / robotHeight
  );

  // Center offset
  const offsetX = (width - robotWidth * scale) / 2 - minX * scale;
  const offsetY = (height - robotHeight * scale) / 2 - minY * scale;

  // Transform function
  function toScreen(x, y) {
    return {
      x: x * scale + offsetX,
      y: height - (y * scale + offsetY)  // Flip Y axis
    };
  }

  // Draw springs
  ctx.strokeStyle = "#00d4ff";
  ctx.lineWidth = 2;
  for (const [m1, m2] of robot.springs) {
    const p1 = toScreen(robot.masses[m1][0], robot.masses[m1][1]);
    const p2 = toScreen(robot.masses[m2][0], robot.masses[m2][1]);
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  }

  // Draw masses
  ctx.fillStyle = "#FFD166";
  for (const [x, y] of robot.masses) {
    const p = toScreen(x, y);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 5, 0, 2 * Math.PI);
    ctx.fill();
  }

  // Draw ground line
  const groundY = height - padding / 2;
  ctx.strokeStyle = "#4a6b80";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, groundY);
  ctx.lineTo(width, groundY);
  ctx.stroke();
}

function renderEmptyRobot() {
  const canvas = document.getElementById("robot-canvas");
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;

  // Clear canvas
  ctx.fillStyle = "#1a1a2e";
  ctx.fillRect(0, 0, width, height);

  // Draw placeholder text
  ctx.fillStyle = "#666";
  ctx.font = "14px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Select a run to view robot", width / 2, height / 2);
}

function renderMask(mask) {
  const grid = document.getElementById("mask-grid");
  grid.innerHTML = "";

  // Flatten if it's a 2D array
  let flatMask = mask;
  if (Array.isArray(mask[0])) {
    flatMask = mask.flat();
  }

  // Create 64 cells for 8x8 grid
  for (let i = 0; i < 64; i++) {
    const cell = document.createElement("div");
    cell.className = "cell";

    // Check if this cell should be filled
    const value = flatMask[i] !== undefined ? flatMask[i] : 0;
    cell.classList.add(value ? "filled" : "empty");

    grid.appendChild(cell);
  }
}

function updateStatusDisplay(status) {
  // Update running status
  const runningEl = document.getElementById("running-status");
  runningEl.textContent = `Running: ${status.running ? "Yes" : "No"}`;
  runningEl.style.color = status.running ? "#4caf50" : "#888";

  // Update algorithm name
  const algEl = document.getElementById("alg-name");
  algEl.textContent = `Algorithm: ${status.algorithm || "None"}`;

  // Update generation
  const genEl = document.getElementById("generations");
  genEl.textContent = `Generation: ${status.generation}/${status.max_generations}`;

  // Update best fitness
  const fitnessEl = document.getElementById("best-fitness");
  fitnessEl.textContent = `Best Fitness: ${status.best_fitness.toFixed(4)}`;

  // Update progress bar
  const progress = document.getElementById("evolution-progress");
  if (status.max_generations > 0) {
    const percentage = (status.generation / status.max_generations) * 100;
    progress.value = percentage;
  } else {
    progress.value = 0;
  }
}

function startStatusPolling() {
  // Stop any existing polling first
  stopStatusPolling();
  // Poll every 2 seconds
  statusInterval = setInterval(fetchStatus, 2000);
}

function stopStatusPolling() {
  if (statusInterval) {
    clearInterval(statusInterval);
    statusInterval = null;
  }
}

// ===== Event Listeners =====

document.addEventListener("DOMContentLoaded", () => {
  // Set default values for inputs
  document.getElementById("pop_size").value = 10;
  document.getElementById("num_gens").value = 50;

  // Add click handlers to buttons
  document.getElementById("start-btn").addEventListener("click", startEvolution);
  document.getElementById("stop-btn").addEventListener("click", stopEvolution);
  document.getElementById("refresh-btn").addEventListener("click", fetchRuns);
  document.getElementById("simulate-btn").addEventListener("click", launchVisualizer);

  // Disable stop and simulate buttons initially
  document.getElementById("stop-btn").disabled = true;
  document.getElementById("simulate-btn").disabled = true;

  // Fetch initial status and runs list
  fetchStatus();
  fetchRuns();

  // Render empty mask grid and robot canvas initially
  renderMask(Array(64).fill(0));
  renderEmptyRobot();
});
