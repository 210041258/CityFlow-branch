/**
 * CityFlow Replay Viewer
 * ---------------------------------------------------------------------------
 *  - container size is synced by delta only (no per-frame removeChildren)
 *  - traffic-light texture is generated once instead of once per road point
 *  - roadnet geometry is copied instead of mutated, so a redraw cannot flip
 *    the map (the old drawNode() negated node.outline on every call)
 *  - traffic-light state is diffed per edge instead of reset wholesale
 *  - road bounds are cached; getLocalBounds() no longer runs per reset
 *  - chart back-stepping rebuilds silently and updates once
 */

'use strict';

/* ============================== constants ============================== */

const BACKGROUND_COLOR      = 0xe8ebed;
const LANE_COLOR            = 0x586970;
const LANE_BORDER_WIDTH     = 1;
const LANE_BORDER_COLOR     = 0x82a8ba;
const LANE_INNER_COLOR      = 0xbed8e8;
const LANE_DASH             = 10;
const LANE_GAP              = 12;
const TRAFFIC_LIGHT_WIDTH   = 3;
const MAX_TRAFFIC_LIGHT_NUM = 100000;
const ROTATE                = 90;
// hi there __---
const CAR_LENGTH = 5;
const CAR_WIDTH  = 2;

const CAR_COLORS = [
    0xf2bfd7, // pink
    0xb7ebe4, // cyan
    0xdbebb7, // blue
    0xf5ddb5,
    0xd4b5f5
];
const CAR_COLORS_NUM = CAR_COLORS.length;

/* Hard cap for the lazy sprite pool (sprites are created on demand). */
const MAX_CAR_SPRITES = 150000;

const LIGHT_RED   = 0xdb635e;
const LIGHT_GREEN = 0x85ee00;
const LIGHT_OTHER = 0x808080;

const TURN_SIGNAL_COLOR  = 0xFFFFFF;
const TURN_SIGNAL_WIDTH  = 1;
const TURN_SIGNAL_LENGTH = 5;

const HIGHLIGHT_COLOR = 0xffc107;
const TRAIL_LEN       = 60;

const FRAME_MS            = 1000 / 60;
const MAX_STEPS_PER_FRAME = 60;

/* ============================== PIXI shim ============================== */

const {
    Application,
    Sprite,
    Graphics,
    Container,
    Texture,
    Rectangle,
    Point
} = PIXI;

const ParticleContainer = PIXI.particles ? PIXI.particles.ParticleContainer
                                         : PIXI.ParticleContainer;

/* ================================ state ================================ */

const controls = {
    replaySpeedMax: 1,
    replaySpeedMin: 0.01,
    replaySpeed: 0.5,
    paused: false
};

let simulation = null;
let roadnet    = null;
let logs       = null;

/** @type {Map<string, object>} */
const nodes = new Map();
/** @type {Map<string, object>} */
const edges = new Map();
/** @type {Map<string, PIXI.Sprite[]>} */
const trafficLightsG = new Map();

let app, viewport, renderer, simulatorContainer;
let carContainer, trafficLightContainer, turnSignalContainer, trailContainer;

let carTexture = null;
let turnSignalTextures = [];

/* Lazily created [carSprite, signalSprite] pairs, indexed by draw order. */
let carPool = [];

/* Edges whose traffic lights were controlled in the previous frame.
   Used to reset only edges that drop out of the schedule. */
let prevControlledEdges = new Set();

let cnt = 0;
let totalStep = 0;

let ready   = false;
let loading = false;

/* Playback bookkeeping */
let lastDrawnStep = -1;
let accumulator   = 0;
let lastTimestamp = 0;
let dirty         = true;

/* Feature state */
let debugMode         = false;
let loopEnabled       = false;
let trailEnabled      = false;
let selectedVehicleId = null;
let searchTerm        = '';
let trailLastStep     = -1;

/** vehicle id -> {x, y} from the previous drawn step */
const prevPositions = new Map();
/** @type {PIXI.Point[]} */
let trailPoints = [];

/* ================================== DOM ================================ */

const nodeCarNum             = document.getElementById('car-num');
const nodeProgressPercentage = document.getElementById('progress-percentage');
const nodeTotalStep          = document.getElementById('total-step-num');
const nodeCurrentStep        = document.getElementById('current-step-num');
const nodeSelectedEntity     = document.getElementById('selected-entity');
const nodeSpeed              = document.getElementById('speed');

const pauseButton      = document.getElementById('pause');
const nodeCanvas       = document.getElementById('simulator-canvas');
const replayControlDom = document.getElementById('replay-control');
const replaySpeedDom   = document.getElementById('replay-speed');
const stepBackBtn      = document.getElementById('step-back');
const stepFwdBtn       = document.getElementById('step-fwd');
const loopToggle       = document.getElementById('loop-toggle');
const resetViewBtn     = document.getElementById('reset-view-btn');
const fullscreenBtn    = document.getElementById('fullscreen-btn');
const vehicleSearch    = document.getElementById('vehicle-search');
const searchBtn        = document.getElementById('search-btn');
const trailToggle      = document.getElementById('trail-toggle');
const themeToggle      = document.getElementById('theme-toggle');
const dropZone         = document.getElementById('drop-zone');

const vehicleDetailsPanel = document.getElementById('vehicle-details');
const detId    = document.getElementById('det-id');
const detPos   = document.getElementById('det-pos');
const detSpeed = document.getElementById('det-speed');
const detLane  = document.getElementById('det-lane');

const infoDOM     = document.getElementById('info');
const selectedDOM = document.getElementById('selected-entity');

const RoadnetFileDom = document.getElementById('roadnet-file');
const ReplayFileDom  = document.getElementById('replay-file');
const ChartFileDom   = document.getElementById('chart-file');

const chartContainerDOM = document.getElementById('chart-container');

/* =============================== helpers =============================== */

function infoAppend(msg) {
    infoDOM.innerText += '- ' + msg + '\n';
}

function infoReset() {
    infoDOM.innerText = '';
}

function transCoord(point) {
    return [point[0], -point[1]];
}

const colorCache = new Map();

function stringHash(str) {
    let hash = 0;
    let p = 127, pPow = 1;
    const m = 1e9 + 9;
    for (let i = 0; i < str.length; i++) {
        hash = (hash + str.charCodeAt(i) * pPow) % m;
        pPow = (pPow * p) % m;
    }
    return hash;
}

function carColorFor(id) {
    let c = colorCache.get(id);
    if (c === undefined) {
        c = CAR_COLORS[stringHash(id) % CAR_COLORS_NUM];
        colorCache.set(id, c);
    }
    return c;
}

function drawLine(graphics, a, b) {
    graphics.moveTo(a.x, a.y);
    graphics.lineTo(b.x, b.y);
}

function drawDashLine(graphics, pointA, pointB, dash = 16, gap = 8) {
    const direct   = pointA.directTo(pointB);
    const distance = pointA.distanceTo(pointB);

    let currentPoint    = pointA;
    let currentDistance = 0;

    while (true) {
        graphics.moveTo(currentPoint.x, currentPoint.y);

        let length;
        let finish = false;
        if (currentDistance + dash >= distance) {
            length = distance - currentDistance;
            finish = true;
        } else {
            length = dash;
        }

        currentPoint = currentPoint.moveAlong(direct, length);
        graphics.lineTo(currentPoint.x, currentPoint.y);

        if (finish) break;
        currentDistance += length;

        if (currentDistance + gap >= distance) break;

        currentPoint = currentPoint.moveAlong(direct, gap);
        currentDistance += gap;
    }
}

function statusToColor(status) {
    switch (status) {
        case 'r': return LIGHT_RED;
        case 'g': return LIGHT_GREEN;
        default:  return LIGHT_OTHER;
    }
}

/** Split a replay line into its car part and its traffic-light part. */
function parseLogLine(line) {
    const sep  = line.indexOf(';');
    const cars = sep === -1 ? line : line.slice(0, sep);
    const tls  = sep === -1 ? ''   : line.slice(sep + 1);
    return { cars: cars.split(','), tls: tls.split(',') };
}

/* ================================= theme =============================== */

function setTheme(dark) {
    document.body.classList.toggle('dark', dark);
    localStorage.setItem('cityflow-dark', dark ? '1' : '0');
}

function initTheme() {
    const saved = localStorage.getItem('cityflow-dark');
    const dark  = saved !== null
        ? saved === '1'
        : !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);

    themeToggle.innerHTML = dark
        ? '<i class="fas fa-sun h5"></i>'
        : '<i class="fas fa-moon h5"></i>';
    setTheme(dark);
}

themeToggle.addEventListener('click', function () {
    const dark = !document.body.classList.contains('dark');
    themeToggle.innerHTML = dark
        ? '<i class="fas fa-sun h5"></i>'
        : '<i class="fas fa-moon h5"></i>';
    setTheme(dark);
});

initTheme();

/* ============================= file loading ============================ */

const roadnetData = [];
const replayData  = [];
const chartData   = [];

function handleChooseFile(labelDom) {
    return function (evt) {
        const file = evt.target.files[0];
        if (file) labelDom.innerText = file.name;
    };
}

function uploadFile(store, file, callback) {
    const reader = new FileReader();
    reader.onloadstart = () => infoAppend('Loading ' + file.name);
    reader.onerror = function () {
        infoAppend('Loading ' + file.name + ' failed');
        loading = false;
    };
    reader.onload = function (e) {
        infoAppend(file.name + ' loaded');
        store[0] = e.target.result;
        callback();
    };
    try {
        reader.readAsText(file);
    } catch (e) {
        infoAppend('Loading failed');
        console.error(e);
        loading = false;
    }
}

RoadnetFileDom.addEventListener('change',
    handleChooseFile(document.getElementById('roadnet-label')), false);
ReplayFileDom.addEventListener('change',
    handleChooseFile(document.getElementById('replay-label')), false);
ChartFileDom.addEventListener('change',
    handleChooseFile(document.getElementById('chart-label')), false);

document.getElementById('start-btn').addEventListener('click', function () {
    const roadnetFile = RoadnetFileDom.files[0];
    const replayFile  = ReplayFileDom.files[0];
    const chartFile   = ChartFileDom.files[0] || null;

    if (!roadnetFile || !replayFile) {
        infoAppend('Please choose both a roadnet (.json) and a replay (.txt) file');
        return;
    }
    loadFiles(roadnetFile, replayFile, chartFile);
});

function loadFiles(roadnetFile, replayFile, chartFile) {
    if (loading) return;
    loading = true;
    infoReset();

    uploadFile(roadnetData, roadnetFile, function () {
        uploadFile(replayData, replayFile, function () {
            if (chartFile) {
                uploadFile(chartData, chartFile, function () {
                    parseAndDraw(true);
                });
            } else {
                parseAndDraw(false);
            }
        });
    });
}

function parseAndDraw(hasChart) {
    infoAppend('drawing roadnet');
    ready = false;
    document.getElementById('guide').classList.add('d-none');
    hideCanvas();

    try {
        simulation = JSON.parse(roadnetData[0]);
    } catch (e) {
        infoAppend('Parsing roadnet file failed');
        loading = false;
        return;
    }
    if (!simulation || !simulation.static ||
        !Array.isArray(simulation.static.nodes) ||
        !Array.isArray(simulation.static.edges)) {
        infoAppend('Roadnet file does not contain a valid static road network');
        loading = false;
        return;
    }

    logs = replayData[0].split('\n').filter(l => l.trim().length > 0);
    if (!logs.length) {
        infoAppend('Replay file is empty');
        loading = false;
        return;
    }

    totalStep = logs.length;

    showChart = !!hasChart;
    if (showChart) {
        try {
            const lines = chartData[0].split('\n').filter(l => l.trim().length);
            chartLog = [];
            for (let i = 0; i < totalStep; ++i) {
                const raw = lines[i + 1];
                chartLog.push(raw
                    ? raw.split(/[ \t]+/).filter(s => s.length).map(parseFloat)
                    : []);
            }
            chartContainerDOM.classList.remove('d-none');
            chart.init(lines[0] || '', Math.max(1, (chartLog[0] || []).length), totalStep);
        } catch (e) {
            console.error(e);
            infoAppend('Reading chart file failed');
            showChart = false;
            chartContainerDOM.classList.add('d-none');
        }
    } else {
        chartContainerDOM.classList.add('d-none');
    }

    finishLoad();
}

function finishLoad() {
    controls.paused = false;
    cnt = 0;
    debugMode    = !!(document.getElementById('debug-mode') || {}).checked;
    loopEnabled  = loopToggle.checked;
    trailEnabled = trailToggle.checked;

    resetPlaybackState();

    selectedVehicleId = null;
    searchTerm = '';
    vehicleSearch.value = '';
    vehicleDetailsPanel.classList.add('d-none');
    nodeSelectedEntity.innerText = '—';

    // Draw after the browser has had a chance to lay the canvas out.
    setTimeout(function () {
        try {
            drawRoadnet();
        } catch (e) {
            console.error(e);
            infoAppend('Drawing roadnet failed');
            loading = false;
            return;
        }
        ready = true;
        loading = false;
        dirty = true;
        infoAppend('Start replaying');
    }, 200);
}

/* ============================ drag and drop ============================ */

['dragenter', 'dragover'].forEach(function (evt) {
    nodeCanvas.addEventListener(evt, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add('drag-over');
    }, false);
});

['dragleave', 'drop'].forEach(function (evt) {
    nodeCanvas.addEventListener(evt, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove('drag-over');
    }, false);
});

nodeCanvas.addEventListener('drop', function (e) {
    handleDroppedFiles(e.dataTransfer.files);
}, false);

function handleDroppedFiles(files) {
    if (loading) return;

    let roadnetFile = null, replayFile = null, chartFile = null;
    for (let i = 0; i < files.length; ++i) {
        const name = files[i].name.toLowerCase();
        if (name.endsWith('.json')) roadnetFile = files[i];
        else if (name.endsWith('.txt')) replayFile = files[i];
        else if (name.endsWith('.csv') || name.endsWith('.log')) chartFile = files[i];
    }

    if (!roadnetFile || !replayFile) {
        infoAppend('Drag & drop requires both a roadnet (.json) and a replay (.txt) file');
        return;
    }
    loadFiles(roadnetFile, replayFile, chartFile);
}

/* ============================== playback =============================== */

function updateReplaySpeed(speed) {
    speed = Math.min(speed, controls.replaySpeedMax);
    speed = Math.max(speed, controls.replaySpeedMin);
    controls.replaySpeed = speed;
    replayControlDom.value = (speed * 100).toFixed(0);
    replaySpeedDom.innerHTML = speed.toFixed(2);
}

updateReplaySpeed(0.5);

document.getElementById('slow-btn').addEventListener('click', function () {
    updateReplaySpeed(controls.replaySpeed - 0.1);
});

document.getElementById('fast-btn').addEventListener('click', function () {
    updateReplaySpeed(controls.replaySpeed + 0.1);
});

replayControlDom.addEventListener('change', function () {
    updateReplaySpeed(replayControlDom.value / 100);
});
replayControlDom.addEventListener('input', function () {
    updateReplaySpeed(replayControlDom.value / 100);
});

function resetPlaybackState() {
    prevPositions.clear();
    trailPoints   = [];
    trailLastStep = -1;
    lastDrawnStep = -1;
    accumulator   = 0;
    lastTimestamp = 0;
    if (trailContainer) trailContainer.clear();
}

function togglePause() {
    if (controls.paused && !loopEnabled && cnt >= totalStep - 1) {
        // Restart from the beginning when "play" is pressed at the end.
        cnt = 0;
        resetPlaybackState();
    }
    controls.paused = !controls.paused;
    lastTimestamp = 0;
    dirty = true;
}

function advanceStep() {
    if (cnt >= totalStep - 1) {
        if (loopEnabled) {
            cnt = 0;
            resetPlaybackState();
            return true;
        }
        controls.paused = true;
        return false;
    }
    cnt++;
    return true;
}

function stepForward() {
    if (!ready) return;
    controls.paused = true;
    cnt = (cnt + 1) % totalStep;
    if (cnt === 0) resetPlaybackState();
    dirty = true;
}

function stepBackward() {
    if (!ready) return;
    controls.paused = true;
    cnt = (cnt - 1 + totalStep) % totalStep;
    if (cnt === totalStep - 1) resetPlaybackState();
    dirty = true;
}

pauseButton.addEventListener('click', togglePause);
stepBackBtn.addEventListener('click', stepBackward);
stepFwdBtn.addEventListener('click', stepForward);

loopToggle.addEventListener('change', function () {
    loopEnabled = loopToggle.checked;
});

trailToggle.addEventListener('change', function () {
    trailEnabled = trailToggle.checked;
    if (!trailEnabled) {
        trailPoints   = [];
        trailLastStep = -1;
        if (trailContainer) trailContainer.clear();
    }
    dirty = true;
});

nodeCanvas.addEventListener('dblclick', function () {
    if (ready) togglePause();
});

resetViewBtn.addEventListener('click', function () {
    if (!ready || !simulatorContainer || !viewport) return;
    fitView();
});

fullscreenBtn.addEventListener('click', function () {
    if (!document.fullscreenElement) {
        nodeCanvas.requestFullscreen().catch(function () {});
    } else {
        document.exitFullscreen().catch(function () {});
    }
});

document.addEventListener('fullscreenchange', function () {
    fullscreenBtn.innerHTML = document.fullscreenElement
        ? '<i class="fas fa-compress-arrows-alt"></i> Exit Fullscreen'
        : '<i class="fas fa-expand-arrows-alt"></i> Fullscreen';
    if (document.fullscreenElement && viewport) {
        const w = nodeCanvas.offsetWidth;
        const h = nodeCanvas.offsetHeight;
        renderer.resize(w, h);
        if (typeof viewport.resize === 'function') viewport.resize(w, h);
        computeRoadBounds();
        fitView();
    }
});

/* ============================== selection ============================== */

function selectVehicle(id) {
    selectedVehicleId = id;
    nodeSelectedEntity.innerText = id;
    vehicleSearch.value = id;
    searchTerm = id;
    vehicleDetailsPanel.classList.remove('d-none');
    dirty = true;
}

function clearSelection() {
    selectedVehicleId = null;
    searchTerm = '';
    nodeSelectedEntity.innerText = '—';
    vehicleSearch.value = '';
    vehicleDetailsPanel.classList.add('d-none');
    trailPoints   = [];
    trailLastStep = -1;
    if (trailContainer) trailContainer.clear();
    dirty = true;
}

function runSearch() {
    if (!ready) return;
    searchTerm = vehicleSearch.value.trim();
    if (!searchTerm) {
        clearSelection();
        return;
    }
    const { cars } = parseLogLine(logs[cnt]);
    let match = null;
    for (const entry of cars) {
        if (!entry) continue;
        const parts = entry.split(' ');
        if (parts.length >= 4 && parts[3].indexOf(searchTerm) !== -1) {
            match = parts[3];
            break;
        }
    }
    if (!match) {
        nodeSelectedEntity.innerText = searchTerm + ' (not in step)';
        vehicleDetailsPanel.classList.add('d-none');
        selectedVehicleId = searchTerm;
        trailPoints   = [];
        trailLastStep = -1;
        dirty = true;
        infoAppend('Vehicle not found in current step: ' + searchTerm);
        return;
    }
    selectedVehicleId = match;
    vehicleSearch.value = match;
    searchTerm = match;
    trailPoints   = [];
    trailLastStep = -1;
    infoAppend('Searching for vehicle: ' + searchTerm);
    dirty = true;
}

searchBtn.addEventListener('click', runSearch);

vehicleSearch.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') {
        e.preventDefault();
        runSearch();
    } else if (e.key === 'Escape') {
        clearSelection();
    }
});

/* ============================== keyboard =============================== */

const KEY = {
    LEFT: 37, UP: 38, RIGHT: 39, DOWN: 40,
    MINUS: 189, EQUAL: 187, P: 80,
    LEFT_BRACKET: 219, RIGHT_BRACKET: 221,
    ONE: 49, TWO: 50, SPACE: 32, ESC: 27
};

const keyDown = new Set();

function isTypingTarget(el) {
    if (!el) return false;
    const tag = el.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
}

document.addEventListener('keydown', function (e) {
    if (isTypingTarget(e.target)) return;
    if (!ready) return;

    switch (e.keyCode) {
        case KEY.P:
        case KEY.SPACE:
            e.preventDefault();
            togglePause();
            break;
        case KEY.ONE:
            updateReplaySpeed(controls.replaySpeed / 1.5);
            break;
        case KEY.TWO:
            updateReplaySpeed(controls.replaySpeed * 1.5);
            break;
        case KEY.LEFT_BRACKET:
            stepBackward();
            break;
        case KEY.RIGHT_BRACKET:
            stepForward();
            break;
        case KEY.ESC:
            clearSelection();
            break;
        default:
            keyDown.add(e.keyCode);
    }
});

document.addEventListener('keyup', function (e) {
    keyDown.delete(e.keyCode);
});

/* ================================ canvas =============================== */

function initCanvas() {
    const w = nodeCanvas.offsetWidth  || window.innerWidth;
    const h = nodeCanvas.offsetHeight || window.innerHeight;

    app = new Application({
        width: w,
        height: h,
        transparent: false,
        backgroundColor: BACKGROUND_COLOR
    });

    const view = app.view || app.canvas;
    nodeCanvas.appendChild(view);
    view.classList.add('d-none');

    renderer = app.renderer;
    renderer.autoResize = true;
    renderer.resize(w, h);

    app.ticker.add(run);

    let resizeQueued = false;
    window.addEventListener('resize', function () {
        if (resizeQueued) return;
        resizeQueued = true;
        requestAnimationFrame(function () {
            resizeQueued = false;
            if (!app) return;
            const nw = nodeCanvas.offsetWidth  || window.innerWidth;
            const nh = nodeCanvas.offsetHeight || window.innerHeight;
            renderer.resize(nw, nh);
            if (viewport && typeof viewport.resize === 'function') {
                viewport.resize(nw, nh);
            }
            // recompute the cached fit after the viewport resized
            computeRoadBounds();
            fitView();
        });
    });
}

function showCanvas() {
    document.getElementById('spinner').classList.add('d-none');
    if (app) (app.view || app.canvas).classList.remove('d-none');
}

function hideCanvas() {
    document.getElementById('spinner').classList.remove('d-none');
    if (app) (app.view || app.canvas).classList.add('d-none');
}

/* Cached at load time: simulatorContainer.getLocalBounds() is O(children),
   and the roadnet geometry never changes at runtime. */
let roadBounds = null;

function computeRoadBounds() {
    if (!simulatorContainer) {
        roadBounds = null;
        return;
    }
    roadBounds = simulatorContainer.getLocalBounds();
}

function fitView() {
    if (!viewport || !simulatorContainer) return;

    if (!roadBounds) computeRoadBounds();
    if (!roadBounds || !roadBounds.width || !roadBounds.height) return;

    const padding = 40;
    const scale = Math.min(
        (renderer.width  - padding * 2) / roadBounds.width,
        (renderer.height - padding * 2) / roadBounds.height
    );
    viewport.setZoom(Math.max(0.01, Math.min(1, scale)), true);
    viewport.moveCenter(
        roadBounds.x + roadBounds.width  / 2,
        roadBounds.y + roadBounds.height / 2
    );
}

/* ============================== roadnet ================================ */

function drawRoadnet() {
    // Clean up the previous run before rebuilding.
    if (simulatorContainer) {
        simulatorContainer.destroy({ children: true });
        simulatorContainer = null;
    }
    if (viewport) {
        viewport.destroy({ children: true });
        viewport = null;
    }
    app.stage.removeChildren();
    roadBounds = null;

    viewport = new Viewport.Viewport({
        screenWidth:  renderer.width,
        screenHeight: renderer.height,
        interaction:  renderer.plugins.interaction
    });
    viewport.drag().pinch().wheel().decelerate();
    app.stage.addChild(viewport);

    simulatorContainer = new Container();
    viewport.addChild(simulatorContainer);

    roadnet = simulation.static;
    nodes.clear();
    edges.clear();
    trafficLightsG.clear();
    prevControlledEdges = new Set();
    colorCache.clear();

    // Build our own geometry objects so the source JSON is never mutated.
    for (let i = 0, len = roadnet.nodes.length; i < len; ++i) {
        const raw = roadnet.nodes[i];
        nodes.set(raw.id, {
            id: raw.id,
            virtual: raw.virtual,
            width: raw.width,
            outline: raw.outline,
            point: new Point(...transCoord(raw.point))
        });
    }

    for (let i = 0, len = roadnet.edges.length; i < len; ++i) {
        const raw = roadnet.edges[i];
        edges.set(raw.id, {
            id: raw.id,
            nLane: raw.nLane,
            laneWidths: raw.laneWidths,
            from: nodes.get(raw.from),
            to:   nodes.get(raw.to),
            points: raw.points.map(p => new Point(...transCoord(p)))
        });
    }

    /* --- map --- */
    trafficLightContainer = new ParticleContainer(MAX_TRAFFIC_LIGHT_NUM, { tint: true });

    let mapContainer = null;
    let mapGraphics  = null;
    if (debugMode) {
        mapContainer = new Container();
        simulatorContainer.addChild(mapContainer);
    } else {
        mapGraphics = new Graphics();
        simulatorContainer.addChild(mapGraphics);
    }

    for (const node of nodes.values()) {
        if (node.virtual) continue;
        let g = debugMode ? new Graphics() : mapGraphics;
        if (debugMode) mapContainer.addChild(g);
        drawNode(node, g);
    }

    // One 1x1 white texture reused by every traffic light sprite.
    const lightG = new Graphics();
    lightG.lineStyle(TRAFFIC_LIGHT_WIDTH, 0xFFFFFF);
    lightG.moveTo(0, 0);
    lightG.lineTo(1, 0);
    const lightTexture = renderer.generateTexture(lightG);
    lightG.destroy();

    for (const edge of edges.values()) {
        let g = debugMode ? new Graphics() : mapGraphics;
        if (debugMode) mapContainer.addChild(g);
        drawEdge(edge, g, lightTexture);
    }

    simulatorContainer.addChild(trafficLightContainer);

    /* --- car textures --- */
    const carG = new Graphics();
    carG.lineStyle(0);
    carG.beginFill(0xFFFFFF, 0.8);
    carG.drawRect(0, 0, CAR_LENGTH, CAR_WIDTH);
    carG.endFill();
    carTexture = renderer.generateTexture(carG);
    carG.destroy();

    // Three bands of exactly one CAR_WIDTH each: left / straight / right.
    const signalG = new Graphics();
    signalG.beginFill(TURN_SIGNAL_COLOR, 0.7);
    signalG.drawRect(0, 0,             TURN_SIGNAL_LENGTH, TURN_SIGNAL_WIDTH);
    signalG.drawRect(0, CAR_WIDTH,     TURN_SIGNAL_LENGTH, TURN_SIGNAL_WIDTH);
    signalG.drawRect(0, 2 * CAR_WIDTH, TURN_SIGNAL_LENGTH, TURN_SIGNAL_WIDTH);
    signalG.endFill();
    const signalTexture = renderer.generateTexture(signalG);
    signalG.destroy();

    turnSignalTextures = [
        new Texture(signalTexture, new Rectangle(0, 0,             TURN_SIGNAL_LENGTH, CAR_WIDTH)),
        new Texture(signalTexture, new Rectangle(0, CAR_WIDTH,     TURN_SIGNAL_LENGTH, CAR_WIDTH)),
        new Texture(signalTexture, new Rectangle(0, 2 * CAR_WIDTH, TURN_SIGNAL_LENGTH, CAR_WIDTH))
    ];

    /* --- containers --- */
    carPool = [];
    carContainer = debugMode
        ? new Container()
        : new ParticleContainer(MAX_CAR_SPRITES, { rotation: true, tint: true });

    turnSignalContainer = new ParticleContainer(MAX_CAR_SPRITES, { rotation: true, tint: true });
    trailContainer = new Graphics();

    simulatorContainer.addChild(carContainer);
    simulatorContainer.addChild(turnSignalContainer);
    simulatorContainer.addChild(trailContainer);

    // Cache the road bounds once, after the geometry is on stage.
    computeRoadBounds();

    fitView();
    showCanvas();

    return true;
}

function drawNode(node, graphics) {
    const outline = node.outline;

    graphics.beginFill(LANE_COLOR);
    for (let i = 0; i < outline.length; i += 2) {
        const x =  outline[i];
        const y = -outline[i + 1];      // never mutate the source array
        if (i === 0) graphics.moveTo(x, y);
        else         graphics.lineTo(x, y);
    }
    graphics.endFill();

    if (debugMode) {
        const poly = [];
        for (let i = 0; i < outline.length; i += 2) {
            poly.push(outline[i], -outline[i + 1]);
        }
        graphics.hitArea    = new PIXI.Polygon(poly);
        graphics.interactive = true;
        graphics.on('mouseover', function () {
            selectedDOM.innerText = node.id;
            graphics.alpha = 0.5;
        });
        graphics.on('mouseout', function () {
            graphics.alpha = 1;
        });
    }
}

function drawEdge(edge, graphics, lightTexture) {
    const from   = edge.from;
    const to     = edge.to;
    const points = edge.points;

    let pointA, pointAOffset, pointB, pointBOffset;
    let prevPointBOffset = null;

    let roadWidth = 0;
    for (let i = 0; i < edge.laneWidths.length; ++i) roadWidth += edge.laneWidths[i];

    const coords  = [];
    const coords1 = [];

    for (let i = 1; i < points.length; ++i) {
        if (i === 1) {
            pointA       = points[0].moveAlongDirectTo(points[1], from.virtual ? 0 : from.width);
            pointAOffset = points[0].directTo(points[1]).rotate(ROTATE);
        } else {
            pointA       = points[i - 1];
            pointAOffset = prevPointBOffset;
        }

        if (i === points.length - 1) {
            pointB       = points[i].moveAlongDirectTo(points[i - 1], to.virtual ? 0 : to.width);
            pointBOffset = points[i - 1].directTo(points[i]).rotate(ROTATE);
        } else {
            pointB       = points[i];
            pointBOffset = points[i - 1].directTo(points[i + 1]).rotate(ROTATE);
        }
        prevPointBOffset = pointBOffset;

        /* Traffic lights at the head of the edge. */
        if (i === points.length - 1 && !to.virtual) {
            const edgeLights = [];
            let prevOffset = 0;
            let offset = 0;
            for (let lane = 0; lane < edge.nLane; ++lane) {
                offset += edge.laneWidths[lane];

                const light = new Sprite(lightTexture);
                light.anchor.set(0, 0.5);
                light.scale.set(offset - prevOffset, 1);
                light.tint = LIGHT_OTHER;   // default = unsignalized

                const p = pointB.moveAlong(pointBOffset, prevOffset);
                light.position.set(p.x, p.y);
                light.rotation = pointBOffset.getAngleInRadians();

                edgeLights.push(light);
                trafficLightContainer.addChild(light);

                prevOffset = offset;
            }
            trafficLightsG.set(edge.id, edgeLights);
        }

        /* Road surface. */
        graphics.lineStyle(LANE_BORDER_WIDTH, LANE_BORDER_COLOR, 1);
        drawLine(graphics, pointA, pointB);

        const pointA1 = pointA.moveAlong(pointAOffset, roadWidth);
        const pointB1 = pointB.moveAlong(pointBOffset, roadWidth);

        graphics.lineStyle(0);
        graphics.beginFill(LANE_COLOR);

        coords.push(pointA.x, pointA.y, pointB.x, pointB.y);
        coords1.push(pointA1.y, pointA1.x, pointB1.y, pointB1.x);

        graphics.drawPolygon([
            pointA.x, pointA.y,
            pointB.x, pointB.y,
            pointB1.x, pointB1.y,
            pointA1.x, pointA1.y
        ]);
        graphics.endFill();

        /* Lane dividers. */
        let offset = 0;
        for (let lane = 0; lane < edge.nLane - 1; ++lane) {
            offset += edge.laneWidths[lane];
            graphics.lineStyle(LANE_BORDER_WIDTH, LANE_INNER_COLOR);
            drawDashLine(
                graphics,
                pointA.moveAlong(pointAOffset, offset),
                pointB.moveAlong(pointBOffset, offset),
                LANE_DASH,
                LANE_GAP
            );
        }
    }

    if (debugMode) {
        const hitCoords = coords.concat(coords1.reverse());
        graphics.interactive = true;
        graphics.hitArea     = new PIXI.Polygon(hitCoords);
        graphics.on('mouseover', function () {
            graphics.alpha = 0.5;
            selectedDOM.innerText = edge.id;
        });
        graphics.on('mouseout', function () {
            graphics.alpha = 1;
        });
    }
}

/* ============================ main loop ================================ */

function run() {
    if (!ready) return;

    const now = performance.now();
    if (lastTimestamp === 0) lastTimestamp = now;
    let dt = now - lastTimestamp;
    lastTimestamp = now;
    if (dt > 250) dt = 250;                 // tab was hidden / breakpoint hit

    if (!controls.paused) {
        // Matches the old timing: at speed 1 -> one step per frame @60fps.
        accumulator += controls.replaySpeed * controls.replaySpeed * (dt / FRAME_MS);

        let budget = MAX_STEPS_PER_FRAME;
        while (accumulator >= 1 && budget > 0) {
            accumulator -= 1;
            budget--;
            if (!advanceStep()) {
                accumulator = 0;
                break;
            }
        }
        if (budget <= 0) accumulator = 0;
    }

    if (dirty || lastDrawnStep !== cnt) {
        try {
            drawStep(cnt);
        } catch (e) {
            console.error(e);
            infoAppend('Error occurred when drawing');
            ready = false;
        }
    }
}

/* ============================== drawing ================================ */

/* Sprite pool: sprites are created once.  The ParticleContainer is resized
   by delta only, so when the car count is stable there are zero addChild /
   removeChild calls per frame. */
function getCarSprites(index) {
    let pair = carPool[index];
    if (pair) return pair;

    const car = new Sprite(carTexture);
    car.anchor.set(1, 0.5);

    if (debugMode) {
        car.interactive = true;
        car.buttonMode  = true;
        car.on('mouseover', function () {
            selectedDOM.innerText = car.name;
            car.alpha = 0.8;
        });
        car.on('mouseout', function () {
            car.alpha = 1;
            if (selectedVehicleId !== car.name) selectedDOM.innerText = '—';
        });
        car.on('click', function () {
            selectVehicle(car.name);
        });
    }

    const signal = new Sprite(turnSignalTextures[1]);
    signal.anchor.set(1, 0.5);

    pair = [car, signal];
    carPool[index] = pair;
    return pair;
}

/* Resize a container down to `target` children, or up from the pool.
   Only touches the tail, so the cost is proportional to the *delta*, not
   the total number of cars. */
function syncContainerSize(container, target, spriteIndex) {
    const children = container.children;
    while (children.length > target) {
        container.removeChildAt(children.length - 1);
    }
    while (children.length < target) {
        const idx = children.length;
        const pair = carPool[idx];
        if (!pair) return;          // shouldn't happen: pool grew alongside
        container.addChild(pair[spriteIndex]);
    }
}

function drawTrailGeometry() {
    trailContainer.clear();
    if (!trailEnabled || trailPoints.length < 2) return;

    for (let i = 0; i < trailPoints.length - 1; ++i) {
        const alpha = (i + 1) / trailPoints.length;
        trailContainer.lineStyle(2, HIGHLIGHT_COLOR, alpha);
        trailContainer.moveTo(trailPoints[i].x,     trailPoints[i].y);
        trailContainer.lineTo(trailPoints[i + 1].x, trailPoints[i + 1].y);
    }
}

function updateChartForStep(step) {
    if (!showChart || !chart.chart) return;
    if (step === chart.ptr) return;

    if (step < chart.ptr || step === 0) {
        // Rebuild silently, then update exactly once.
        chart.clear();
        for (let i = 0; i <= step; ++i) {
            chart.pushSilent(chartLog[i] || []);
        }
    } else {
        // Forward step (possibly multiple steps at once).
        for (let i = chart.ptr + 1; i <= step; ++i) {
            chart.pushSilent(chartLog[i] || []);
        }
    }
    chart.ptr = step;
    chart.chart.update();
}

/* Only touch lights on edges that are controlled this step, then reset the
   few edges that dropped out. Saves one full pass over every light. */
function updateTrafficLights(tlLogs) {
    const currentlyControlled = new Set();

    for (const entry of tlLogs) {
        if (!entry) continue;

        const parts = entry.split(' ');
        const edgeId = parts[0];
        currentlyControlled.add(edgeId);

        const lights = trafficLightsG.get(edgeId);
        if (!lights) continue;

        for (let i = 0; i < parts.length - 1; ++i) {
            const sprite = lights[i];
            if (!sprite) continue;
            const status = parts[i + 1];
            sprite.tint  = statusToColor(status);
            sprite.alpha = status === 'i' ? 0 : 1;
        }
    }

    if (prevControlledEdges.size) {
        for (const edgeId of prevControlledEdges) {
            if (currentlyControlled.has(edgeId)) continue;
            const lights = trafficLightsG.get(edgeId);
            if (!lights) continue;
            for (const light of lights) {
                light.tint  = LIGHT_OTHER;
                light.alpha = 1;
            }
        }
    }
    prevControlledEdges = currentlyControlled;
}

function drawCars(carLogs, step) {
    let totalSpeed    = 0;
    let movingCars    = 0;
    let foundSelected = false;
    let carCount      = 0;

    for (const entry of carLogs) {
        if (!entry) continue;

        const carLog = entry.split(' ');
        if (carLog.length < 7) continue;

        const x  =  parseFloat(carLog[0]);
        const y  = -parseFloat(carLog[1]);
        const a  = 2 * Math.PI - (parseFloat(carLog[2]) || 0);
        const vid = carLog[3];
        const laneChange = (parseInt(carLog[4], 10) || 0) + 1;
        const length = parseFloat(carLog[5]);
        const width  = parseFloat(carLog[6]);

        /* per-vehicle speed, derived from previous step */
        const prev = prevPositions.get(vid);
        let speed = 0;
        if (prev) {
            const dx = x - prev.x;
            const dy = y - prev.y;
            speed = Math.sqrt(dx * dx + dy * dy);
        }
        prevPositions.set(vid, { x, y });

        if (speed > 0.01) {
            totalSpeed += speed;
            movingCars++;
        }

        const isSelected    = selectedVehicleId !== null && selectedVehicleId === vid;
        const isSearchMatch = !!searchTerm && vid.indexOf(searchTerm) !== -1;
        const [car, signal] = getCarSprites(carCount);

        car.position.set(x, y);
        car.rotation = a;
        car.name     = vid;
        car.tint     = (isSelected || isSearchMatch) ? HIGHLIGHT_COLOR : carColorFor(vid);
        car.scale.set(length / CAR_LENGTH, width / CAR_WIDTH);

        signal.position.set(x, y);
        signal.rotation = a;
        signal.texture  = turnSignalTextures[laneChange] || turnSignalTextures[1];
        signal.scale.set(length / CAR_LENGTH, width / CAR_WIDTH);

        carCount++;

        if (isSelected) {
            foundSelected = true;
            detId.innerText    = vid;
            detPos.innerText   = x.toFixed(1) + ', ' + y.toFixed(1);
            detSpeed.innerText = speed.toFixed(2) + ' units/step';
            detLane.innerText  = laneChange;

            if (trailEnabled && trailLastStep !== step) {
                trailPoints.push(new Point(x, y));
                if (trailPoints.length > TRAIL_LEN) trailPoints.shift();
                trailLastStep = step;
            }
        }
    }

    // Shrink/grow the containers by the delta only.
    syncContainerSize(carContainer,        carCount, 0);
    syncContainerSize(turnSignalContainer, carCount, 1);

    if (!foundSelected) {
        trailPoints   = [];
        trailLastStep = -1;
    }

    return {
        carCount,
        averageSpeed: movingCars > 0 ? totalSpeed / movingCars : 0,
        foundSelected
    };
}

function updateHud(step, cars) {
    nodeSpeed.innerText = cars.averageSpeed.toFixed(2);

    if (cars.foundSelected) {
        nodeSelectedEntity.innerText = selectedVehicleId;
        vehicleDetailsPanel.classList.remove('d-none');
    } else if (selectedVehicleId) {
        nodeSelectedEntity.innerText = selectedVehicleId + ' (not in step)';
    }

    nodeCarNum.innerText             = cars.carCount;
    nodeTotalStep.innerText          = totalStep;
    nodeCurrentStep.innerText        = step + 1;
    nodeProgressPercentage.innerText = (step / totalStep * 100).toFixed(2) + '%';
}

function drawStep(step) {
    if (!logs || step < 0 || step >= logs.length) return;

    updateChartForStep(step);

    if (step !== lastDrawnStep + 1) {
        prevPositions.clear();
        trailPoints   = [];
        trailLastStep = -1;
    }

    const { cars: carLogs, tls: tlLogs } = parseLogLine(logs[step]);
    updateTrafficLights(tlLogs);
    const cars = drawCars(carLogs, step);
    updateHud(step, cars);
    drawTrailGeometry();

    lastDrawnStep = step;
    dirty = false;
}

/* ================================ chart ================================ */

let chartLog  = [];
let showChart = false;

const chart = {
    max_steps: 3600,
    data: { labels: [], series: [[]] },
    options: {
        showPoint: false,
        lineSmooth: false,
        axisX: { showGrid: false, showLabel: false }
    },
    chart: null,
    ptr: 0,

    init: function (title, seriesCnt, maxStep) {
        document.getElementById('chart-title').innerText = title;

        if (this.chart) {
            this.chart.destroy();
            this.chart = null;
        }

        this.max_steps   = Math.max(1, maxStep);
        this.data.labels = new Array(this.max_steps);
        this.data.series = [];
        for (let i = 0; i < seriesCnt; ++i) this.data.series.push([]);

        this.chart = new Chartist.Line('#chart', this.data, this.options);
        this.ptr   = -1;
    },

    /** Append without triggering a chart re-render. */
    pushSilent: function (value) {
        for (let i = 0; i < value.length; ++i) {
            if (!this.data.series[i]) this.data.series[i] = [];
            const s = this.data.series[i];
            s.push(value[i]);
            if (s.length > this.max_steps) s.shift();
        }
    },

    addData: function (value) {
        if (!this.chart) return;
        this.pushSilent(value);
        this.chart.update();
    },

    clear: function () {
        for (let i = 0; i < this.data.series.length; ++i) this.data.series[i] = [];
        this.ptr = -1;
    }
};

/* =============================== bootstrap ============================= */

initCanvas();
