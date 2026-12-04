
// Interactive previews: a video of the plain frames of a sequence with the regions of
// the groundtruth and the trackers drawn over it on a canvas. The regions come from a
// per-preview script (<identifier>.overlay.js) that calls votOverlayData. It is loaded
// lazily, and as a script because a page opened from disk cannot fetch files.
//
// Under the picture every track has a line: its name (a toggle) and its overlap with
// the groundtruth. The lines are also the scrubber. A corner inset follows the target
// enlarged.

(function () {

    var players = {};

    // Page-wide choices: trackers switched off, trails, the inset and the speed apply to
    // every preview. A group never switched takes the state its track asks for.
    var visible = {};
    var settings = {trails: true, zoom: true, rate: 1};

    var FAILURE = 2, CRASH = 3;
    var LEVELS = "0123456789abcdefghijklmnopqrstuvwxyz";
    var TRAIL = 24;       // frames a trail reaches back
    var ROW = 20;         // height of a line of the timeline, in CSS pixels

    var ICONS = {
        play: "M5 3.5v13l11-6.5z",
        pause: "M5 3.5h3.5v13H5zM11.5 3.5H15v13h-3.5z",
        back: "M14.5 4v12L6.5 10zM4.5 4h2v12h-2z",
        forward: "M5.5 4v12l8-6zM13.5 4h2v12h-2z",
        full: "M3.5 8V3.5H8v1.6H5.1V8zM12 3.5h4.5V8h-1.6V5.1H12zM3.5 12h1.6v2.9H8v1.6H3.5zM14.9 12h1.6v4.5H12v-1.6h2.9z"
    };

    function element(tag, cls, text) {
        var node = document.createElement(tag);
        if (cls) { node.className = cls; }
        if (text !== undefined) { node.textContent = text; }
        return node;
    }

    function icon(name) {
        var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("viewBox", "0 0 20 20");
        svg.setAttribute("aria-hidden", "true");
        var path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("d", ICONS[name]);
        svg.appendChild(path);
        return svg;
    }

    function button(cls, title, content) {
        var node = element("button", cls);
        node.type = "button";
        node.title = title;
        node.setAttribute("aria-label", title);
        if (typeof content === "string") { node.textContent = content; } else { node.appendChild(content); }
        return node;
    }

    function shown(track) {
        var state = visible[track.group];
        return state === undefined ? track.visible !== false : state;
    }

    // The run of a track for the chosen run of the preview; a track with a single run
    // (the groundtruth) uses it everywhere.
    function runOf(player, track) {
        if (track.runs.length === 1) { return track.runs[0]; }
        var run = track.runs[player.run];
        if (!run && player.data.fallback) {
            for (var i = 0; i < track.runs.length; i++) {
                if (track.runs[i]) { return track.runs[i]; }
            }
        }
        return run || null;
    }

    function regionAt(run, frame) {
        if (!run || frame < run.s || frame >= run.s + run.r.length) { return null; }
        return run.r[frame - run.s];
    }

    function isShape(region) {
        return region !== null && region !== undefined && typeof region !== "number";
    }

    // The box around a region as [x, y, width, height], or null for an empty mask.
    function boxOf(region) {
        if (Array.isArray(region)) { return region; }
        if (region.m) { return region.m[2] > 0 && region.m[3] > 0 ? region.m : null; }
        if (region.c) { return [region.c[0], region.c[1], 0, 0]; }
        if (region.p) {
            var x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
            for (var i = 0; i < region.p.length; i += 2) {
                x1 = Math.min(x1, region.p[i]); x2 = Math.max(x2, region.p[i]);
                y1 = Math.min(y1, region.p[i + 1]); y2 = Math.max(y2, region.p[i + 1]);
            }
            return [x1, y1, x2 - x1, y2 - y1];
        }
        return null;
    }

    // The frames at which a run failed or crashed.
    function marks(run) {
        if (!run.marks) {
            run.marks = {failures: [], crashes: []};
            for (var i = 0; i < run.r.length; i++) {
                if (run.r[i] === FAILURE) { run.marks.failures.push(run.s + i); }
                if (run.r[i] === CRASH) { run.marks.crashes.push(run.s + i); }
            }
        }
        return run.marks;
    }

    // The number of frames in a sorted list that are at or before frame.
    function before(frames, frame) {
        var n = 0;
        while (n < frames.length && frames[n] <= frame) { n++; }
        return n;
    }

    function rgba(color, alpha) {
        var value = parseInt(color.slice(1), 16);
        return "rgba(" + (value >> 16 & 255) + "," + (value >> 8 & 255) + "," + (value & 255) + "," + alpha + ")";
    }

    // A mask is painted into a canvas of its own size once and scaled onto the frame.
    function maskImage(region, color) {
        if (region.image) { return region.image; }
        var width = region.m[2], height = region.m[3];
        var canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        var context = canvas.getContext("2d");
        var image = context.createImageData(width, height);
        var value = parseInt(color.slice(1), 16);
        var position = 0, on = false;
        for (var i = 0; i < region.r.length; i++) {
            if (on) {
                for (var j = position; j < position + region.r[i]; j++) {
                    image.data[4 * j] = value >> 16 & 255;
                    image.data[4 * j + 1] = value >> 8 & 255;
                    image.data[4 * j + 2] = value & 255;
                    image.data[4 * j + 3] = 115;
                }
            }
            position += region.r[i];
            on = !on;
        }
        context.putImageData(image, 0, 0);
        region.image = canvas;
        return canvas;
    }

    // Draws the regions of a frame. ``view`` maps video coordinates to the canvas:
    // x' = view.left + (x - view.x) * view.scale, and the same for y.
    function paintRegions(player, context, view, ratio, withTrails) {
        var data = player.data, frame = player.frame;

        function px(x) { return view.left + (x - view.x) * view.scale; }
        function py(y) { return view.top + (y - view.y) * view.scale; }

        function outline(path, track, emphasised) {
            // A dark line under the coloured one keeps it visible on bright footage.
            var line = (emphasised ? 2.5 : 1.5) * ratio;
            context.setLineDash([]);
            context.lineWidth = line + 2 * ratio;
            context.strokeStyle = "rgba(0,0,0,0.5)";
            path();
            context.stroke();
            context.setLineDash(track.groundtruth ? [5 * ratio, 4 * ratio] : []);
            context.lineWidth = line;
            context.strokeStyle = track.color;
            path();
            context.stroke();
            context.setLineDash([]);
        }

        function dimmed(track) {
            return player.emphasis && player.emphasis !== track.group;
        }

        // Where the tracker has been during the last frames, fading out towards the past.
        function trail(track) {
            var run = runOf(player, track), previous = null;
            context.lineWidth = 1.5 * ratio;
            context.lineCap = "round";
            for (var back = TRAIL; back >= 0; back--) {
                var region = regionAt(run, frame - back);
                var box = isShape(region) ? boxOf(region) : null;
                if (!box) { previous = null; continue; }
                var point = [px(box[0] + box[2] / 2), py(box[1] + box[3] / 2)];
                if (previous) {
                    context.strokeStyle = rgba(track.color, (dimmed(track) ? 0.2 : 0.75) * (1 - back / TRAIL));
                    context.beginPath();
                    context.moveTo(previous[0], previous[1]);
                    context.lineTo(point[0], point[1]);
                    context.stroke();
                }
                previous = point;
            }
        }

        // A cross where the tracker was when it failed or crashed, fading over half a second.
        function lost(track) {
            var run = runOf(player, track);
            if (!run) { return; }
            var all = marks(run).failures.concat(marks(run).crashes);
            for (var i = 0; i < all.length; i++) {
                var age = frame - all[i];
                if (age < 0 || age > 14) { continue; }
                var box = null;
                for (var f = all[i] - 1; f >= Math.max(run.s, all[i] - 30) && !box; f--) {
                    var region = regionAt(run, f);
                    box = isShape(region) ? boxOf(region) : null;
                }
                if (!box) { continue; }
                var x = px(box[0] + box[2] / 2), y = py(box[1] + box[3] / 2), arm = 6 * ratio;
                context.globalAlpha = (dimmed(track) ? 0.3 : 1) * (1 - age / 15);
                outline(function () {
                    context.beginPath();
                    context.moveTo(x - arm, y - arm); context.lineTo(x + arm, y + arm);
                    context.moveTo(x + arm, y - arm); context.lineTo(x - arm, y + arm);
                }, track, false);
                context.globalAlpha = 1;
            }
        }

        function paint(track, masks) {
            var region = regionAt(runOf(player, track), frame);
            if (!isShape(region)) { return; }
            var emphasised = player.emphasis === track.group;
            context.globalAlpha = dimmed(track) ? 0.3 : 1;

            if (region.m) {
                if (masks && region.m[2] > 0 && region.m[3] > 0) {
                    context.drawImage(maskImage(region, track.color), px(region.m[0]), py(region.m[1]),
                        region.m[2] * view.scale, region.m[3] * view.scale);
                }
            } else if (!masks && Array.isArray(region)) {
                outline(function () {
                    context.beginPath();
                    context.rect(px(region[0]), py(region[1]), region[2] * view.scale, region[3] * view.scale);
                }, track, emphasised);
            } else if (!masks && region.p) {
                outline(function () {
                    context.beginPath();
                    for (var i = 0; i < region.p.length; i += 2) {
                        if (i === 0) { context.moveTo(px(region.p[i]), py(region.p[i + 1])); }
                        else { context.lineTo(px(region.p[i]), py(region.p[i + 1])); }
                    }
                    context.closePath();
                }, track, emphasised);
            } else if (!masks && region.c) {
                outline(function () {
                    context.beginPath();
                    context.arc(px(region.c[0]), py(region.c[1]), 4 * ratio, 0, 2 * Math.PI);
                }, track, emphasised);
            }
            context.globalAlpha = 1;
        }

        context.lineJoin = "round";
        var on = data.tracks.filter(shown);
        var trackers = on.filter(function (track) { return !track.groundtruth; });
        var truth = on.filter(function (track) { return track.groundtruth; });

        // Groundtruth masks go under the tracker masks, so its white does not wash them
        // out. Its dashed outline goes on top, so a tracker exactly on it shows through.
        truth.forEach(function (track) { paint(track, true); });
        trackers.forEach(function (track) { paint(track, true); });
        if (withTrails) { trackers.forEach(trail); }
        trackers.forEach(function (track) { paint(track, false); });
        trackers.forEach(lost);
        truth.forEach(function (track) { paint(track, false); });
    }

    // The inset follows the emphasised tracker, else the groundtruth, else the first
    // shown tracker.
    function focusBox(player) {
        var candidates = player.data.tracks.filter(function (track) { return track.groundtruth || shown(track); });
        candidates.sort(function (a, b) {
            function rank(track) {
                if (player.emphasis && track.group === player.emphasis) { return 0; }
                return track.groundtruth ? 1 : 2;
            }
            return rank(a) - rank(b);
        });
        for (var i = 0; i < candidates.length; i++) {
            var region = regionAt(runOf(player, candidates[i]), player.frame);
            var box = isShape(region) ? boxOf(region) : null;
            if (box) { return box; }
        }
        return null;
    }

    function drawZoom(player, ratio) {
        var video = player.video, canvas = player.zoom, label = player.zoomLabel;
        var on = settings.zoom && video.videoWidth > 0;
        var box = on ? focusBox(player) : null;
        if (on && box) {
            // Four times the target, but never less than a 32nd or more than half the frame.
            var least = Math.min(video.videoWidth, video.videoHeight);
            var span = Math.max(least / 32, Math.min(least / 2, 4 * Math.max(box[2], box[3], 4)));
            var target = {x: box[0] + box[2] / 2, y: box[1] + box[3] / 2, span: span};
            if (!player.lens || Math.abs(player.frame - player.lensFrame) > 3) {
                player.lens = target;
            } else if (player.frame !== player.lensFrame) {
                // Follow smoothly; the size settles more slowly than the position.
                player.lens = {x: player.lens.x + 0.35 * (target.x - player.lens.x),
                               y: player.lens.y + 0.35 * (target.y - player.lens.y),
                               span: player.lens.span + 0.12 * (target.span - player.lens.span)};
            }
            player.lensFrame = player.frame;
        }
        if (!on || !player.lens) {
            canvas.style.display = label.style.display = "none";
            return;
        }
        canvas.style.display = label.style.display = "block";

        // Top right corner; moves to the left when the target is under it.
        var stage = player.stage.getBoundingClientRect();
        var size = Math.round(Math.max(120, Math.min(280, stage.width * 0.26, stage.height * 0.42)));
        canvas.style.width = canvas.style.height = size + "px";
        var left = player.lens.x > video.videoWidth * 0.6 && player.lens.y < video.videoHeight * 0.5;
        canvas.classList.toggle("left", left);
        label.classList.toggle("left", left);
        var pixels = Math.round(size * ratio);
        if (canvas.width !== pixels) { canvas.width = canvas.height = pixels; }

        // Keep the window inside the frame; near an edge the target is off-centre.
        var lens = player.lens, context = canvas.getContext("2d");
        var view = {x: Math.max(0, Math.min(video.videoWidth - lens.span, lens.x - lens.span / 2)),
                    y: Math.max(0, Math.min(video.videoHeight - lens.span, lens.y - lens.span / 2)),
                    scale: pixels / lens.span, left: 0, top: 0};
        context.fillStyle = "#000";
        context.fillRect(0, 0, pixels, pixels);
        // Few pixels are shown as they are; many are smoothed.
        context.imageSmoothingEnabled = view.scale / ratio < 6;
        try {
            context.drawImage(video, view.x, view.y, lens.span, lens.span, 0, 0, pixels, pixels);
        } catch (error) { /* no frame decoded yet */ }
        paintRegions(player, context, view, ratio, false);
        label.textContent = "×" + (view.scale / player.scale).toFixed(1);
    }

    function draw(player) {
        var data = player.data, video = player.video, canvas = player.canvas;
        if (!data || !video.videoWidth) { return; }

        var ratio = window.devicePixelRatio || 1;
        var width = Math.round(video.clientWidth * ratio), height = Math.round(video.clientHeight * ratio);
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        // The picture keeps its proportions inside the element, centred.
        var scale = Math.min(width / video.videoWidth, height / video.videoHeight);
        var view = {x: 0, y: 0, scale: scale,
                    left: (width - video.videoWidth * scale) / 2, top: (height - video.videoHeight * scale) / 2};
        player.scale = scale;

        var context = canvas.getContext("2d");
        context.clearRect(0, 0, width, height);
        context.imageSmoothingEnabled = false;
        paintRegions(player, context, view, ratio, settings.trails);
        drawZoom(player, ratio);

        var frame = player.frame;
        var digits = String(data.frames).length;
        player.counter.textContent = ("0000000" + (frame + 1)).slice(-digits);
        player.clock.textContent = (frame / data.fps).toFixed(2) + " s";
        player.head.style.left = (100 * (frame + 0.5) / data.frames) + "%";

        player.rows.forEach(function (row) {
            var text = "";
            if (!row.track.groundtruth) {
                var run = runOf(player, row.track);
                if (run) {
                    var all = marks(run), parts = [];
                    if (all.failures.length) { parts.push(before(all.failures, frame) + " / " + all.failures.length + " failed"); }
                    if (all.crashes.length) { parts.push(before(all.crashes, frame) + " / " + all.crashes.length + " crashed"); }
                    text = parts.join(" · ");
                }
            }
            if (row.tally.textContent !== text) { row.tally.textContent = text; }
        });
    }

    // The line of a track in the timeline. Tracker: overlap with the groundtruth as a
    // filled curve, with ticks at failures and crashes. Groundtruth: a bar where the
    // target is annotated.
    function drawLane(player, row) {
        var data = player.data, canvas = row.lane, track = row.track;
        var ratio = window.devicePixelRatio || 1;
        var width = Math.round(canvas.clientWidth * ratio), height = Math.round(ROW * ratio);
        if (width === 0) { return; }
        canvas.width = width;
        canvas.height = height;
        var context = canvas.getContext("2d");
        context.clearRect(0, 0, width, height);
        var run = runOf(player, track);
        if (!run) { return; }
        var on = shown(track);
        var pad = 3 * ratio, room = height - 2 * pad;

        function frameAt(x) { return Math.floor(x * data.frames / width); }

        if (track.groundtruth) {
            context.fillStyle = on ? "rgba(255,255,255,0.55)" : "rgba(255,255,255,0.2)";
            for (var x = 0; x < width; x++) {
                if (isShape(regionAt(run, frameAt(x)))) { context.fillRect(x, height / 2 - ratio, 1, 2 * ratio); }
            }
            return;
        }

        context.fillStyle = on ? rgba(track.color, 0.85) : "rgba(140,146,158,0.35)";
        for (var column = 0; column < width; column++) {
            // The mean overlap of the frames that fall into this column.
            var first = frameAt(column), last = Math.max(first, frameAt(column + 1) - 1), sum = 0, count = 0;
            for (var frame = first; frame <= last; frame++) {
                var index = frame - run.s;
                if (!run.o || index < 0 || index >= run.o.length || run.o[index] === "-") { continue; }
                sum += LEVELS.indexOf(run.o[index]) / (LEVELS.length - 1);
                count++;
            }
            if (count) {
                var bar = Math.max(ratio, room * sum / count);
                context.fillRect(column, height - pad - bar, 1, bar);
            }
        }
        // Failures and crashes are short ticks along the top, so the curve stays visible.
        var all = marks(run);
        function ticks(frames, color) {
            context.fillStyle = on ? color : "rgba(140,146,158,0.5)";
            frames.forEach(function (frame) {
                context.fillRect(Math.round((frame + 0.5) * width / data.frames - ratio / 2), 0,
                    Math.max(1, Math.round(1.5 * ratio)), 5 * ratio);
            });
        }
        ticks(all.failures, "#ff6b6b");
        ticks(all.crashes, "#ffb224");
    }

    function refresh(player) {
        if (!player.data) { return; }
        player.rows.forEach(function (row) {
            row.root.classList.toggle("off", !shown(row.track));
            row.name.setAttribute("aria-pressed", shown(row.track) ? "true" : "false");
            drawLane(player, row);
        });
        player.trails.setAttribute("aria-pressed", settings.trails ? "true" : "false");
        player.lensButton.setAttribute("aria-pressed", settings.zoom ? "true" : "false");
        player.rates.forEach(function (node) {
            node.setAttribute("aria-pressed", Number(node.getAttribute("data-rate")) === settings.rate ? "true" : "false");
        });
        player.video.playbackRate = settings.rate;
        draw(player);
    }

    function refreshAll() {
        Object.keys(players).forEach(function (id) { refresh(players[id]); });
    }

    function build(player) {
        var data = player.data, video = player.video, controls = player.controls;
        controls.textContent = "";
        player.rows = [];
        player.run = 0;
        player.frame = 0;

        function clamp(frame) { return Math.max(0, Math.min(data.frames - 1, frame)); }

        // Seeking to the middle of a frame's time span shows that frame in every browser.
        function seek(frame) {
            video.currentTime = (clamp(frame) + 0.5) / data.fps;
        }
        function step(by) {
            video.pause();
            seek(player.frame + by);
        }
        function toggle() {
            if (video.paused) {
                if (player.frame >= data.frames - 1) { seek(0); }
                video.play();
            } else {
                video.pause();
            }
        }

        // The bar: transport, position, speed, what is drawn, which run.
        var bar = element("div", "ov-bar");
        var play = button("ov-button ov-play", "Play or pause (space)", icon("play"));
        var back = button("ov-button", "Previous frame (left arrow)", icon("back"));
        var forward = button("ov-button", "Next frame (right arrow)", icon("forward"));
        play.addEventListener("click", toggle);
        back.addEventListener("click", function () { step(-1); });
        forward.addEventListener("click", function () { step(1); });
        bar.appendChild(play);
        bar.appendChild(back);
        bar.appendChild(forward);

        var position = element("div", "ov-position");
        player.counter = element("span", "ov-counter", "");
        position.appendChild(player.counter);
        position.appendChild(element("span", "ov-total", " / " + data.frames));
        player.clock = element("span", "ov-clock", "");
        position.appendChild(player.clock);
        bar.appendChild(position);

        var rates = element("div", "ov-segments");
        player.rates = [[0.25, "¼"], [0.5, "½"], [1, "1×"], [2, "2×"]].map(function (rate) {
            var node = button("ov-segment", "Speed " + rate[0] + "×", rate[1]);
            node.setAttribute("data-rate", rate[0]);
            node.addEventListener("click", function () { settings.rate = rate[0]; refreshAll(); });
            rates.appendChild(node);
            return node;
        });
        bar.appendChild(rates);

        player.trails = button("ov-toggle", "Show where each tracker has just been", "trails");
        player.trails.addEventListener("click", function () { settings.trails = !settings.trails; refreshAll(); });
        player.lensButton = button("ov-toggle", "Follow the target in an enlarged picture", "zoom");
        player.lensButton.addEventListener("click", function () { settings.zoom = !settings.zoom; refreshAll(); });
        bar.appendChild(player.trails);
        bar.appendChild(player.lensButton);

        if (data.runs.length > 1) {
            var select = element("select", "ov-run");
            select.title = "Run";
            data.runs.forEach(function (name, index) {
                var option = element("option", null, name);
                option.value = index;
                select.appendChild(option);
            });
            select.addEventListener("change", function () {
                player.run = parseInt(select.value, 10);
                player.lens = null;
                refresh(player);
            });
            bar.appendChild(select);
        }

        bar.appendChild(element("span", "ov-space"));

        function every(state) {
            data.tracks.forEach(function (track) { visible[track.group] = state; });
            refreshAll();
        }
        var all = button("ov-text", "Show every track", "all");
        var none = button("ov-text", "Hide every track", "none");
        all.addEventListener("click", function () { every(true); });
        none.addEventListener("click", function () { every(false); });
        bar.appendChild(all);
        bar.appendChild(none);

        var full = button("ov-button", "Full screen", icon("full"));
        full.addEventListener("click", function () {
            if (document.fullscreenElement) { document.exitFullscreen(); }
            else if (player.root.requestFullscreen) { player.root.requestFullscreen(); }
        });
        bar.appendChild(full);
        controls.appendChild(bar);

        // The timeline: a line per track, and over all of them the position in the video.
        var lanes = element("div", "ov-lanes");
        data.tracks.forEach(function (track) {
            var row = element("div", "ov-row");
            var name = button("ov-name", "Show or hide " + track.label, "");
            var dot = element("span", "ov-dot" + (track.groundtruth ? " groundtruth" : ""));
            dot.style.color = track.color;
            name.appendChild(dot);
            name.appendChild(element("span", "ov-label", track.label));
            var tally = element("span", "ov-tally", "");
            name.appendChild(tally);
            name.addEventListener("click", function () {
                visible[track.group] = !shown(track);
                refreshAll();
            });
            row.addEventListener("mouseenter", function () { player.emphasis = track.group; draw(player); });
            row.addEventListener("mouseleave", function () { player.emphasis = null; draw(player); });
            var lane = element("canvas", "ov-lane");
            row.appendChild(name);
            row.appendChild(lane);
            lanes.appendChild(row);
            player.rows.push({track: track, root: row, name: name, tally: tally, lane: lane});
        });
        var scrub = element("div", "ov-scrub");
        player.head = element("div", "ov-head");
        scrub.appendChild(player.head);
        lanes.appendChild(scrub);
        controls.appendChild(lanes);

        // Pressing or dragging anywhere on the lines moves the video there.
        function scrubTo(event) {
            var box = scrub.getBoundingClientRect();
            seek(Math.floor(data.frames * (event.clientX - box.left) / box.width));
        }
        scrub.addEventListener("pointerdown", function (event) {
            scrub.setPointerCapture(event.pointerId);
            player.scrubbing = true;
            scrubTo(event);
        });
        scrub.addEventListener("pointermove", function (event) {
            if (player.scrubbing) { scrubTo(event); return; }
            // Hovering a line emphasises it, like hovering its name.
            var box = scrub.getBoundingClientRect();
            var row = player.rows[Math.floor((event.clientY - box.top) / (box.height / player.rows.length))];
            var group = row ? row.track.group : null;
            if (group !== player.emphasis) { player.emphasis = group; draw(player); }
        });
        scrub.addEventListener("pointerleave", function () {
            if (player.emphasis) { player.emphasis = null; draw(player); }
        });
        scrub.addEventListener("pointerup", function () { player.scrubbing = false; });
        scrub.addEventListener("pointercancel", function () { player.scrubbing = false; });

        player.stage.addEventListener("click", toggle);
        player.root.addEventListener("keydown", function (event) {
            if (event.target.tagName === "SELECT") { return; }
            if (event.key === " ") { toggle(); }
            else if (event.key === "ArrowLeft") { step(event.shiftKey ? -10 : -1); }
            else if (event.key === "ArrowRight") { step(event.shiftKey ? 10 : 1); }
            else { return; }
            event.preventDefault();
        });

        function state() {
            play.replaceChild(icon(video.paused ? "play" : "pause"), play.firstChild);
        }
        video.addEventListener("play", state);
        video.addEventListener("pause", state);

        if (video.requestVideoFrameCallback) {
            // The time of the frame on screen, so the regions stay in step with the picture.
            var presented = function (now, metadata) {
                player.frame = clamp(Math.round(metadata.mediaTime * data.fps));
                draw(player);
                video.requestVideoFrameCallback(presented);
            };
            video.requestVideoFrameCallback(presented);
        } else {
            var poll = function () {
                var frame = clamp(Math.floor(video.currentTime * data.fps + 0.001));
                if (frame !== player.frame) {
                    player.frame = frame;
                    draw(player);
                }
                if (!video.paused) { window.requestAnimationFrame(poll); }
            };
            video.addEventListener("play", function () { window.requestAnimationFrame(poll); });
        }
        // Some browsers show nothing until a frame is asked for.
        function first() {
            if (video.paused && video.currentTime === 0) { seek(0); }
        }
        if (video.readyState >= 1) { first(); } else { video.addEventListener("loadedmetadata", first, {once: true}); }
        ["loadedmetadata", "loadeddata", "seeked"].forEach(function (name) {
            video.addEventListener(name, function () {
                if (!video.requestVideoFrameCallback) {
                    player.frame = clamp(Math.floor(video.currentTime * data.fps + 0.001));
                }
                draw(player);
            });
        });
        refresh(player);
    }

    // Called by the script that holds the regions of one preview.
    window.votOverlayData = function (identifier, data) {
        var player = players[identifier];
        if (!player || player.data) { return; }
        player.data = data;
        build(player);
    };

    function load(player) {
        if (player.requested) { return; }
        player.requested = true;
        // Only what is needed to show the first frame; the rest is read when it is played.
        if (player.video.preload === "none") { player.video.preload = "metadata"; }
        var script = document.createElement("script");
        script.src = player.root.getAttribute("data-source");
        script.onerror = function () { player.controls.textContent = "The regions of this preview could not be loaded."; };
        document.head.appendChild(script);
    }

    function start() {
        var roots = document.querySelectorAll(".overlay-player");
        var observer = null;
        if (window.IntersectionObserver) {
            observer = new IntersectionObserver(function (changes) {
                changes.forEach(function (change) {
                    if (change.isIntersecting) {
                        load(players[change.target.getAttribute("data-overlay")]);
                        observer.unobserve(change.target);
                    }
                });
            }, {rootMargin: "400px"});
        }
        Array.prototype.forEach.call(roots, function (root) {
            var stage = root.querySelector(".overlay-stage");
            var zoom = element("canvas", "ov-zoom");
            var zoomLabel = element("span", "ov-zoom-label", "");
            stage.appendChild(zoom);
            stage.appendChild(zoomLabel);
            var player = {
                root: root, stage: stage,
                video: root.querySelector("video"),
                canvas: root.querySelector("canvas"),
                zoom: zoom, zoomLabel: zoomLabel,
                controls: root.querySelector(".overlay-controls"),
                data: null, rows: [], run: 0, frame: 0, emphasis: null, requested: false,
                lens: null, lensFrame: 0, scale: 1, scrubbing: false
            };
            players[root.getAttribute("data-overlay")] = player;
            // The card takes the keyboard: space plays, the arrows step.
            root.tabIndex = 0;
            if (observer) { observer.observe(root); } else { load(player); }
        });
        var resize = function () { refreshAll(); };
        window.addEventListener("resize", resize);
        document.addEventListener("fullscreenchange", resize);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", start);
    } else {
        start();
    }

})();
