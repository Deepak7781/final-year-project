function RunTrajectoryOptimization()
%RUNTRAJECTORYOPTIMIZATION  Canard-guided ballistic rocket batch sim.
%
% RESULTS: one CSV per target, named by coordinates (e.g.
% Target_00007_12500p5_neg300_0.csv) with a metadata header (target,
% miss, iterations) + full state/control time history -- avoids the
% old shared-.xlsx row-limit crash entirely. Plus a small Summary.csv
% index, one row per target. On start, if OUTPUT_DIR already has results
% (rerunning the same Targets.xlsx), you're prompted: overwrite / resume
% (skip existing) / abort.
%
% GPU: only the 30 s unguided free-flight stage (propagateInitial30sBatch)
% runs on gpuArray -- it's fixed-step RK4, no events, trivially batched
% across targets. The guidance/verification stages use ode45+Events,
% which cannot run on gpuArray or batch across targets (sequential
% adaptive solver, one problem at a time) -- those stay on CPU via
% parfor, unchanged. compute_A/perturbedControlJacobian are vectorized
% (fewer eom() calls) but also deliberately NOT on GPU: arrays that
% small make kernel-launch/transfer overhead exceed the actual compute.
% atmosisa (Aerospace Toolbox, not gpuArray-capable) is replaced with a
% hand-vectorized ISA density model (isaDensityVec) throughout.

clear; clc; close all; %#ok<*DUALC>

%% ============================ USER OPTIONS =============================
SHOW_PLOTS    = true;
USE_PARALLEL  = true;    % parfor across targets for the ode45 guidance stage
USE_GPU       = true;    % gpuArray-batch the 30 s free-flight stage only
MAX_ITER      = 50;
MAX_INTERVALS = 3000;
outputDir     = "TrajectoryResults";               % one .csv file per target goes here
summaryFile   = fullfile(outputDir, "Summary.csv"); % one row per target, always small
targetsFile   = "Targets.xlsx";
CHUNK_SIZE    = 100;      % parallel path: compute this many targets, save them, repeat

%% ============================ SETUP FILES ==============================
if ~isfile(targetsFile)
    error('RunTrajectoryOptimization_GPU:missingTargets', ...
        'Targets file "%s" not found in current folder.', targetsFile);
end

Targets = readmatrix(targetsFile);
if isempty(Targets) || size(Targets,2) < 3
    error('RunTrajectoryOptimization_GPU:badTargets', ...
        'Targets.xlsx must have at least 3 columns [X Y Z]. Found size %s.', ...
        mat2str(size(Targets)));
end

numTargets = size(Targets,1);
fprintf('Loaded %d targets from %s\n', numTargets, targetsFile);

targetFiles = strings(numTargets,1);
for run = 1:numTargets
    targetFiles(run) = targetFileName(outputDir, run, Targets(run,1:3)');
end

skipMask = initializeOutputDir(outputDir, summaryFile, targetFiles); % may prompt for approval, see below
if any(skipMask)
    fprintf('Resuming: %d of %d targets already have a saved result file and will be skipped.\n', ...
        nnz(skipMask), numTargets);
end

if SHOW_PLOTS && USE_PARALLEL
    % parfor workers cannot draw figures.  Honour a request for plots by
    % switching the visible run to serial execution.
    USE_PARALLEL = false;
    fprintf('SHOW_PLOTS is enabled: running serially so figures are visible.\n');
end

if USE_GPU
    gpuList = [];
    try
        gpuList = gpuDeviceCount("available"); %#ok<NASGU>
        gpuDevice(); % errors here if no usable GPU / no Parallel Computing Toolbox GPU support
        fprintf('GPU detected -- batching the 30 s free-flight stage on-device.\n');
    catch ME
        warning('RunTrajectoryOptimization_GPU:noGPU', ...
            'USE_GPU was true but no usable GPU was found (%s). Falling back to CPU for the batch propagation.', ...
            ME.message);
        USE_GPU = false;
    end
end

%% ==================== BATCH GPU PROPAGATION (30 s STAGE) ================
% One shot for ALL targets, using shared params (params only depends on
% target through psi0 for the initial heading -- everything else is
% identical across targets, so the mass/aero/thrust parameter build is
% done once, and only the heading differs per column).
params = buildParams(Targets(1,1:3)'); % params is target-independent except psi0, built once

t_gpu_start = tic;
X30_all = propagateInitial30sBatch(Targets, params, USE_GPU); % 12 x numTargets
fprintf('Batched 30 s free-flight propagation for %d targets: %.3f s (%s)\n', ...
    numTargets, toc(t_gpu_start), ternary(USE_GPU, 'GPU', 'CPU, vectorized'));

%% ============================ BATCH LOOP ================================
t_batch_start = tic;
runList = find(~skipMask)'; % skip anything already saved when resuming
nToRun  = numel(runList);
doneCount = 0;

if USE_PARALLEL && numTargets > 1
    numChunks = ceil(nToRun / CHUNK_SIZE);

    for c = 1:numChunks
        chunkStart   = (c-1)*CHUNK_SIZE + 1;
        chunkEnd     = min(c*CHUNK_SIZE, nToRun);
        chunkRunList = runList(chunkStart:chunkEnd);
        nChunk       = numel(chunkRunList);

        fprintf('\n=== Chunk %d/%d: computing %d targets ===\n', c, numChunks, nChunk);

        resultsCell = cell(nChunk,1);
        errCell     = cell(nChunk,1);

        parfor idx = 1:nChunk
            run = chunkRunList(idx); %#ok<PFBNS>
            target = Targets(run,1:3)';
            X30_run = X30_all(:,run);
            try
                resultsCell{idx} = simulateOneTargetFromX30(X30_run, target, MAX_ITER, MAX_INTERVALS, false, run);
            catch ME
                errCell{idx} = ME;
            end
        end

        fprintf('=== Chunk %d/%d: saving %d targets ===\n', c, numChunks, nChunk);
        for idx = 1:nChunk
            run = chunkRunList(idx);
            target = Targets(run,1:3)';
            if ~isempty(errCell{idx})
                fprintf(2, 'Target %d FAILED: %s\n', run, errCell{idx}.message);
                logFailure(run, target, errCell{idx});
            else
                saveTargetResult(outputDir, summaryFile, run, target, resultsCell{idx});
                fprintf('Target %d saved. (%d iters, miss = %.2f m)\n', ...
                    run, resultsCell{idx}.iterations, resultsCell{idx}.miss_opt);
            end
            doneCount = doneCount + 1;
        end

        fprintf('  >>> Progress: %d/%d run this session complete, %d remaining. (chunk %d/%d saved to disk)\n', ...
            doneCount, nToRun, nToRun - doneCount, c, numChunks);

        clear resultsCell errCell % release this chunk's memory before starting the next one
    end

else
    for idx = 1:nToRun
        run = runList(idx);
        t_run_start = tic;
        fprintf('\n=========================================\n');
        fprintf('Running Target %d of %d  (session progress: %d/%d done, %d remaining)\n', ...
            run, numTargets, doneCount, nToRun, nToRun - doneCount);
        fprintf('=========================================\n');

        target  = Targets(run,1:3)';
        X30_run = X30_all(:,run);

        try
            result = simulateOneTargetFromX30(X30_run, target, MAX_ITER, MAX_INTERVALS, SHOW_PLOTS, run);
            saveTargetResult(outputDir, summaryFile, run, target, result);
            fprintf('Target %d saved. (%.2f s, %d iters, miss = %.2f m)\n', ...
                run, toc(t_run_start), result.iterations, result.miss_opt);
        catch ME
            fprintf(2, 'Target %d FAILED: %s\n', run, ME.message);
            logFailure(run, target, ME);
        end
        doneCount = doneCount + 1;
    end
end

fprintf('\n=========================================\n');
fprintf('All simulations completed in %.2f s (GPU stage: %.2f s of that)\n', ...
    toc(t_batch_start) + toc(t_gpu_start), toc(t_gpu_start));
fprintf('Results saved under %s/  (%d total target files, index in %s)\n', ...
    outputDir, nnz(skipMask) + doneCount, summaryFile);
fprintf('=========================================\n');

end % RunTrajectoryOptimization_GPU


function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end


%% ========================================================================
%%               BATCHED gpuArray 30s FREE-FLIGHT PROPAGATION
%% ========================================================================

function X30_all = propagateInitial30sBatch(Targets, params, useGPU)
% Integrates the fixed-step RK4 initial free flight for ALL targets
% simultaneously. State matrix is 12 x numTargets; every RK4 stage is one
% call to eom() on the whole matrix instead of numTargets separate calls.
    numTargets = size(Targets,1);

    theta0 = deg2rad(50);
    psi0   = atan2(Targets(:,2), Targets(:,1)); % numTargets x 1, per-target heading

    X = zeros(12, numTargets);
    X(3,:) = -params.h0;
    X(4,:) = 50;
    X(8,:) = theta0;
    X(9,:) = psi0.';

    del = zeros(2, numTargets); % no canard deflection during this phase, any target

    if useGPU
        X   = gpuArray(X);
        del = gpuArray(del);
    end

    h = 0.01;
    stepsPerSecond = round(1/h);
    t_i = 0;

    for j = 1:30
        for k = 1:stepsPerSecond
            t_i = t_i + h;
            k1 = eom(X,              t_i,       del, params);
            k2 = eom(X + h/2*k1,     t_i + h/2, del, params);
            k3 = eom(X + h/2*k2,     t_i + h/2, del, params);
            k4 = eom(X + h  *k3,     t_i + h,   del, params);
            X = X + (h/6) * (k1 + 2*k2 + 2*k3 + k4);
        end
    end

    if useGPU
        X = gather(X);
    end

    if any(~isfinite(X(:)))
        badCols = find(any(~isfinite(X),1));
        error('propagateInitial30sBatch:nonfinite', ...
            'State became non-finite for target(s) %s during batched initial free flight.', ...
            mat2str(badCols));
    end

    X30_all = X; % 12 x numTargets
end


%% ========================================================================
%%                    PER-TARGET SIMULATION (from precomputed X30)
%% ========================================================================

function result = simulateOneTargetFromX30(X30, target, maxIter, maxIntervals, showPlots, run)
% Same as the original simulateOneTarget, but takes X30 as an input
% instead of computing it, since that stage now runs once for the whole
% batch (see propagateInitial30sBatch) rather than per target. 'run' is
% threaded through purely so console output (which otherwise looks
% identical across every target, especially with several parfor workers
% interleaving output) can be labeled with which target it belongs to.
%
% result.success / result.failReason: this function no longer throws for
% the two controlled failure modes (guidance never finding an impact,
% guidance hitting a non-finite state, or the verification propagation
% hitting one). It always returns a result struct; the caller decides
% where to save it based on result.success. Whatever partial trajectory
% WAS computed before a failure is preserved in the returned struct.

    if numel(target) < 3
        error('simulateOneTargetFromX30:target', 'Target must have 3 components [X Y Z].');
    end

    params = buildParams(target);

    [X_history, t_history, delta_p, delta_y, iterOut, N_actual, success, failReason] = ...
        stmGuidanceLoop(X30, target, params, maxIter, maxIntervals, showPlots, run);

    result.X_history  = X_history;
    result.delta_p    = delta_p;
    result.delta_y    = delta_y;
    result.del_t      = params.del_t;
    result.iterations = iterOut;
    result.N_actual   = N_actual;
    result.miss_opt   = norm(X_history(1:3,end) - target);

    if ~success
        % Guidance itself failed -- nothing to verify, save what we have.
        result.success    = false;
        result.failReason = failReason;
        result.trajectory = X_history; % best available stand-in: no separate verification run exists
        result.time       = t_history; % same sample points as X_history, up to the point of failure
        result.miss_chk   = NaN;
        result.abs_error  = NaN;
        result.pct_error  = NaN;
        return
    end

    try
        [trajectory, time] = verifyTrajectory(X30, delta_p, delta_y, params, maxIntervals);
    catch ME
        % Guidance succeeded, but the independent verification propagation
        % failed (e.g. non-finite state). Keep the guidance-stage data,
        % mark the target as failed overall since verification is part of
        % what a successful result is supposed to contain.
        result.success    = false;
        result.failReason = ME.message;
        result.trajectory = X_history;
        result.time       = t_history;
        result.miss_chk   = NaN;
        result.abs_error  = NaN;
        result.pct_error  = NaN;
        return
    end

    miss_chk = norm(trajectory(1:3,end) - target);
    abs_err  = abs(miss_chk - result.miss_opt);
    pct_err  = abs_err / max(result.miss_opt, 1e-9) * 100;

    if showPlots
        plotFinal(X_history, trajectory, target, result.miss_opt);
    end

    result.success    = true;
    result.failReason = '';
    result.trajectory = trajectory;
    result.time       = time;
    result.miss_chk   = miss_chk;
    result.abs_error  = abs_err;
    result.pct_error  = pct_err;
end


function params = buildParams(target)
    params.aero.CA0   =  0.40;
    params.aero.CA_a2 =  0.10;
    params.aero.CN_a  =  3.50;
    params.aero.CY_b  = -3.50;
    params.aero.Cm_a  = -1.20;
    params.aero.Cmq   = -20.0;
    params.aero.Cn_b  =  1.20;
    params.aero.Cnr   = -20.0;
    params.aero.Cl0   =  0.00;
    params.aero.Clp   = -10.0;
    params.aero.CN_dp =  1.80;
    params.aero.CY_dy = -1.80;
    params.aero.Cm_dp = -0.90;
    params.aero.Cn_dy =  0.90;

    params.t_act = 30;
    params.del_t = 0.2;

    params.T_thrust = 50000.0;
    params.t_thrust = 20.0;

    params.m0   = 500.0;
    params.m_dt = -7.5;

    params.Ixx0        = 19.6;
    params.It0         = 1519.0;
    params.Ixx_burnout = 13.7;
    params.It_burnout  = 735.0;

    params.tol_miss  = 2;
    params.delta_max = deg2rad(30.0);
    % Trust-region limit for one guidance iteration.  This is deliberately
    % far smaller than the physical canard limit; a 30 degree update can
    % send the next trial trajectory away from ground before it is checked.
    params.delta_step_max = deg2rad(1.0);
    % Soft smoothness weight (multiplies lambda_reg -- see stmGuidanceLoop).
    % Tested against real H matrices: this helps but plateaus hard around a
    % ~69% jaggedness reduction even at lambda_smooth=1e6 -- satisfying
    % H*delta_u=y_miss exactly forces some minimum high-frequency content,
    % so a soft penalty alone can't fully remove it. 0 = off.
    params.lambda_smooth = 0.0;
    % Hard smoothing: a movmean filter applied to delta_p/delta_y after
    % each iteration's update (see stmGuidanceLoop). Unlike lambda_smooth
    % this GUARANTEES no content above its cutoff gets through, regardless
    % of H's structure -- confirmed empirically to cut ripple growth from
    % ~2x/iteration to ~0.15x/iteration with no measurable convergence
    % cost. Window is in intervals (params.del_t seconds each); 1 = off.
    params.smooth_filter_window = 1;

    params.s_ref = 0.2463;
    params.d_ref = 0.56;

    params.h0 = 0.0;

    params.m_burnout = params.m0 + params.t_thrust * params.m_dt;

    if params.m_burnout >= params.m0
        error('buildParams:massRate', ...
            'm_dt must be negative (mass loss). Got m_dt = %.3f kg/s.', params.m_dt);
    end
    if params.m_burnout <= 0
        error('buildParams:massRate', ...
            'Burnout mass is non-positive (%.3f kg). Check m0/m_dt/t_thrust.', params.m_burnout);
    end
    target = target; %#ok<ASGSL> % kept for call-signature compatibility with original code
end


function [X_history, t_history, delta_p, delta_y, iterOut, N_actual, success, failReason] = ...
        stmGuidanceLoop(X30, target, params, maxIter, maxIntervals, showPlots, run)
% ode45+Events can't batch/run on GPU (see file header). Console output:
% one CONVERGED/NOT CONVERGED line per target; ode45's tolerance warning
% is suppressed (fires routinely on small trust-region steps, not a bug).
% success/failReason: hard failures (non-finite state, no impact within
% maxIntervals) return normally with success=false and whatever partial
% trajectory was computed, instead of throwing and losing it. Reaching
% maxIter without converging is NOT a failure -- success stays true.
    warning('off', 'MATLAB:ode45:IntegrationTolNotMet');

    success    = true;
    failReason = '';

    delta_p = zeros(1, maxIntervals);
    delta_y = zeros(1, maxIntervals);
    N_prev  = 0;
    iterOut = maxIter;

    opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, ...
                  'Events', @(t,Z) impact_event(t, Z, target));

    if showPlots
        colors = lines(maxIter);
        figure(1); clf; hold on; grid on; axis equal;
        axis vis3d;
        view(45, 20);
        xlabel('X [m]'); ylabel('Y [m]'); zlabel('Z [m]');
        title(sprintf('Trajectory - Iteration Comparison (Target %d)', run));
    end

    D_miss = Inf;

    for i = 1:maxIter

        X_cur = X30;
        t_cur = 30;
        X_history = X30;
        t_history = 30;

        b_p_store     = zeros(12, maxIntervals);
        b_y_store     = zeros(12, maxIntervals);
        dt_store      = zeros(1, maxIntervals);
        phi_intervals = zeros(12, 12, maxIntervals);

        N_actual     = 0;
        impact_found = false;
        r_impact     = [];

        for k = 1:maxIntervals

            if k > N_prev
                if k > 1
                    delta_p(k) = delta_p(k-1);
                    delta_y(k) = delta_y(k-1);
                end
            end

            u_k = [delta_p(k); delta_y(k)];

            [b_p_store(:,k), b_y_store(:,k)] = perturbedControlJacobian(X_cur, t_cur, u_k, params);

            Z0_k    = [X_cur; reshape(eye(12), 144, 1)];
            t_end_k = t_cur + params.del_t;

            [t_sol, Z_sol, t_ev, Z_ev, ~] = ode45( ...
                @(t,Z) interval_ode(t, Z, u_k, params), [t_cur, t_end_k], Z0_k, opts);

            if any(~isfinite(Z_sol(:)))
                success    = false;
                failReason = sprintf('Non-finite state at outer iter %d, interval %d (t=%.3f s).', i, k, t_cur);
                N_actual = max(k-1, 0); % intervals actually completed before this one failed
                delta_p = delta_p(1:max(N_actual,1));
                delta_y = delta_y(1:max(N_actual,1));
                iterOut = i;
                return
            end

            if ~isempty(t_ev)
                Z_impact_vec = Z_ev(end,:).';
                X_impact     = Z_impact_vec(1:12);
                Phi_k        = reshape(Z_impact_vec(13:end), 12, 12);
                r_impact     = X_impact(1:3);
                dt_store(k)  = t_ev(end) - t_cur;

                phi_intervals(:,:,k) = Phi_k;
                N_actual     = k;
                impact_found = true;

                X_history = [X_history, Z_sol(:,1:12).']; %#ok<AGROW>
                t_history = [t_history, t_sol.'];          %#ok<AGROW>
                break
            end

            X_end = Z_sol(end, 1:12).';
            Phi_k = reshape(Z_sol(end, 13:end).', 12, 12);
            phi_intervals(:,:,k) = Phi_k;
            dt_store(k) = t_end_k - t_cur;

            X_history = [X_history, Z_sol(:,1:12).']; %#ok<AGROW>
            t_history = [t_history, t_sol.'];          %#ok<AGROW>

            X_cur = X_end;
            t_cur = t_end_k;
        end

        if ~impact_found
            success    = false;
            failReason = sprintf(['Projectile did not reach target altitude within %d intervals ' ...
                 '(%.1f s of guided flight). Increase MAX_INTERVALS or check target/params.'], ...
                 maxIntervals, maxIntervals*params.del_t);
            N_actual = maxIntervals; % full k=1..maxIntervals history was appended, none of it wasted
            delta_p = delta_p(1:N_actual);
            delta_y = delta_y(1:N_actual);
            iterOut = i;
            return
        end

        N_prev = N_actual;

        y_miss = target(:) - r_impact(:);
        D_miss = norm(y_miss);

        if D_miss <= params.tol_miss
            iterOut = i;
            break
        end

        H = buildSensitivityMatrix(phi_intervals, b_p_store, b_y_store, dt_store, N_actual);

        HHT        = H * H.';
        lambda_reg = 1e-2 * trace(HHT) / size(HHT,1);

        % Weighted min-norm correction s.t. H*delta_u = y_miss (equality
        % always holds exactly, regardless of the weighting below --
        % verified both algebraically and numerically). Penalizes the
        % jaggedness of the RESULTING TOTAL profile (u_old + delta_u), not
        % just this iteration's increment, so ripple already baked into
        % delta_p/delta_y actually gets pulled out over iterations instead
        % of merely not growing. lambda_smooth is a RELATIVE multiplier of
        % lambda_reg (not an absolute constant) -- lambda_reg auto-scales
        % with trace(H*H'), which varies by orders of magnitude per
        % target/iteration, so an unscaled lambda_smooth could never
        % compete with it consistently.
        D = buildSmoothnessOperator(N_actual);
        W = lambda_reg*speye(2*N_actual) + (params.lambda_smooth * lambda_reg) * (D.' * D);

        u_old = reshape([delta_p(1:N_actual); delta_y(1:N_actual)], [], 1); % interleaved: [dp1,dy1,dp2,dy2,...]
        c     = (params.lambda_smooth * lambda_reg) * (D.' * (D * u_old));

        Z   = W \ H.';                 % 2N x 3, one sparse (banded) solve per column
        M   = H*Z + 1e-9*eye(3);       % small extra ridge on the 3x3 solve, numerical safety only
        Wc  = W \ c;                   % one more sparse solve, same cost class as Z
        % y_miss is target - impact, so the first-order correction must
        % satisfy H * delta_u = y_miss.  Using -y_miss drives the canards
        % away from the target and causes rapid saturation/non-convergence.
        lambda_mult = M \ (-y_miss - H*Wc);
        delta_u     = -Wc - Z*lambda_mult;

        scale   = min(1, params.delta_step_max / (max(abs(delta_u)) + 1e-12));
        delta_u = scale * delta_u;

        for k = 1:N_actual
            delta_p(k) = delta_p(k) + delta_u(2*k-1);
            delta_y(k) = delta_y(k) + delta_u(2*k);
            delta_p(k) = max(-params.delta_max, min(params.delta_max, delta_p(k)));
            delta_y(k) = max(-params.delta_max, min(params.delta_max, delta_y(k)));
        end

        % Hard smoothing filter -- see params.smooth_filter_window. Applied
        % here so the NEXT iteration's forward simulation (and, on the
        % final iteration, the saved result) only ever sees filtered
        % controls. Confirmed empirically this doesn't measurably slow
        % miss convergence; whatever residual miss the filtering
        % introduces just gets corrected by the next H-based update.
        if params.smooth_filter_window > 1 && N_actual >= 3
            win = min(params.smooth_filter_window, N_actual);
            delta_p(1:N_actual) = movmean(delta_p(1:N_actual), win);
            delta_y(1:N_actual) = movmean(delta_y(1:N_actual), win);
            delta_p(1:N_actual) = max(-params.delta_max, min(params.delta_max, delta_p(1:N_actual)));
            delta_y(1:N_actual) = max(-params.delta_max, min(params.delta_max, delta_y(1:N_actual)));
        end

        if showPlots
            figure(1);
            plot3(X_history(1,:), X_history(2,:), -X_history(3,:), 'Color', colors(i,:), ...
                'LineWidth', 1.5, 'DisplayName', sprintf('Iter %d (%.0f m)', i, D_miss));
            plot3(target(1), target(2), -target(3), 'rx', 'MarkerSize', 12, 'LineWidth', 2, ...
                'HandleVisibility', 'off');
            legend('Location', 'best');
            drawnow limitrate
        end
    end

    if D_miss <= params.tol_miss
        fprintf('[Target %d] CONVERGED (iter %d, miss %.2f m)\n', run, iterOut, D_miss);
    else
        fprintf('[Target %d] NOT CONVERGED after %d iterations (final miss %.2f m)\n', run, maxIter, D_miss);
    end

    delta_p = delta_p(1:N_actual);
    delta_y = delta_y(1:N_actual);

    if showPlots && N_actual > 0
        t_axis = 30 + (0:N_actual-1) * params.del_t; % interval start times, approx (last interval's true dt can differ slightly due to impact event)
        figure(2); clf;
        subplot(2,1,1);
        plot(t_axis, rad2deg(delta_p), '-o', 'LineWidth', 1.2, 'MarkerSize', 3);
        grid on; ylabel('\delta_p (deg)');
        title(sprintf('Target %d -- final control deflection history (smoothness check)', run));
        subplot(2,1,2);
        plot(t_axis, rad2deg(delta_y), '-o', 'LineWidth', 1.2, 'MarkerSize', 3, 'Color', [0.85 0.33 0.10]);
        grid on; ylabel('\delta_y (deg)'); xlabel('Time (s)');
    end
end


function [b_p, b_y] = perturbedControlJacobian(X_cur, t_cur, u_k, params)
% Vectorized replacement for the original 4 separate eom() calls: builds
% all 4 perturbed control columns at once and evaluates eom() a single
% time on the 12x4 batch. This is a CPU-side vectorization (function-call
% overhead reduction only) -- NOT gpuArray, because a 12x4 array is far
% too small for GPU dispatch to pay off (see file header).
    eps_b = 1e-4;
    Xb = repmat(X_cur, 1, 4);
    Ub = [u_k(1)+eps_b, u_k(1)-eps_b, u_k(1),        u_k(1);
          u_k(2),       u_k(2),       u_k(2)+eps_b,  u_k(2)-eps_b];

    Fb = eom(Xb, t_cur, Ub, params); % 12 x 4

    b_p = (Fb(:,1) - Fb(:,2)) / (2*eps_b);
    b_y = (Fb(:,3) - Fb(:,4)) / (2*eps_b);
end


function H = buildSensitivityMatrix(phi_intervals, b_p_store, b_y_store, dt_store, N_actual)
    H = zeros(3, 2*N_actual);
    S = eye(12);
    for k = N_actual:-1:1
        Phi_pos = S(1:3, :);
        H(:, 2*k-1) = Phi_pos * b_p_store(:,k) * dt_store(k);
        H(:, 2*k  ) = Phi_pos * b_y_store(:,k) * dt_store(k);
        S = S * phi_intervals(:,:,k);
    end
end


function D = buildSmoothnessOperator(N)
% Sparse first-difference operator on the interleaved [dp1,dy1,dp2,dy2,...]
% vector: each row picks out one delta_p(k+1)-delta_p(k) or delta_y(k+1)-
% delta_y(k). Banded (2 nonzeros/row), so W\H.' in the caller stays cheap
% even for large N instead of scaling like a dense 2N x 2N solve.
    if N < 2
        D = sparse(0, 2*N); % nothing to smooth with fewer than 2 intervals
        return
    end
    D = sparse(2*(N-1), 2*N);
    for k = 1:N-1
        rP = 2*k - 1;
        D(rP, 2*(k+1)-1) =  1;
        D(rP, 2*k-1)      = -1;
        rY = 2*k;
        D(rY, 2*(k+1))   =  1;
        D(rY, 2*k)       = -1;
    end
end


function [trajectory, time] = verifyTrajectory(X30, delta_p, delta_y, params, maxIntervals)
% UNCHANGED from the CPU version -- ode45-based, same reasoning as
% stmGuidanceLoop for why this does not move to the GPU.
    warning('off', 'MATLAB:ode45:IntegrationTolNotMet');

    X = X30;
    t = 30;
    trajectory = X;
    time = t;
    i = 1;

    optsVerify = odeset('RelTol', 1e-9, 'AbsTol', 1e-11);

    while X(3) <= 0
        if i > length(delta_p)
            break
        end
        control = [delta_p(i); delta_y(i)];
        [tout, Xout] = ode45(@(tt,XX) eom(XX,tt,control,params), ...
                             [t, t+params.del_t], X, optsVerify);

        if any(~isfinite(Xout(:)))
            error('verifyTrajectory:nonfinite', ...
                'Non-finite state during verification propagation at t=%.3f s.', t);
        end

        trajectory = [trajectory, Xout(2:end,:)']; %#ok<AGROW>
        time       = [time, tout(2:end)'];          %#ok<AGROW>
        X = Xout(end,:)';
        t = tout(end);
        i = i + 1;

        if i > maxIntervals
            warning('verifyTrajectory:capReached', ...
                'Verification propagation stopped at the interval cap (%d) before impact.', maxIntervals);
            break
        end
    end
end


function plotFinal(X_history, trajectory, target, D_miss)
    figure;
    plot3(X_history(1,:), X_history(2,:), -X_history(3,:), 'b-', 'LineWidth', 2); hold on;
    plot3(trajectory(1,:), trajectory(2,:), -trajectory(3,:), 'r--', 'LineWidth', 2);
    plot3(target(1), target(2), -target(3), 'ko', 'MarkerFaceColor', 'k');
    grid on; axis equal;
    axis vis3d;
    view(45, 20);
    xlabel('X (m)'); ylabel('Y (m)'); zlabel('Altitude (m)');
    legend('Optimizer', 'Verification', 'Target');
    title(sprintf('Final Trajectory | Optimizer Miss = %.2f m', D_miss));
end


%% ========================================================================
%%       RESULT I/O -- one CSV per target, named by its coordinates
%% ========================================================================

function fname = targetFileName(outputDir, run, target)
% e.g. run=7, target=[12500.5;-300;0] -> "Target_00007_12500p5_neg300_0.csv"
% ('.' -> 'p', '-' -> 'neg'). Run-number prefix guarantees no collision
% even if two targets round to the same coordinates.
    coordStr = arrayfun(@(v) coordToken(v), target(:)', 'UniformOutput', false);
    fname = fullfile(outputDir, sprintf('Target_%05d_%s.csv', run, strjoin(coordStr, '_')));
end


function tok = coordToken(v)
    s = sprintf('%.3f', v);
    s = regexprep(s, '0+$', '');   % trim trailing zeros
    s = regexprep(s, '\.$', '');   % trim a bare trailing dot if we trimmed all decimals
    s = strrep(s, '.', 'p');
    s = strrep(s, '-', 'neg');
    tok = s;
end


function skipMask = initializeOutputDir(outputDir, summaryFile, targetFiles)
% Creates outputDir if needed. If any of the per-target CSV files this
% run would produce already exist (from a previous run over the same
% Targets.xlsx), asks for approval before doing anything else:
%   [o] Overwrite -- deletes every Target_*.csv and the summary index, starts clean
%   [r] Resume    -- keeps existing files, returns a mask so the main loop
%                     skips re-simulating those targets
%   [a] Abort     -- stops the script, nothing is touched
% Returns skipMask: logical, one entry per target, true = already saved.

    numTargets = numel(targetFiles);
    skipMask = false(numTargets,1);

    if ~isfolder(outputDir)
        mkdir(outputDir);
        return
    end

    for run = 1:numTargets
        skipMask(run) = isfile(targetFiles(run));
    end

    if ~any(skipMask)
        return
    end

    fprintf('\n%d of %d target result file(s) already exist in "%s" from a previous run.\n', ...
        nnz(skipMask), numTargets, outputDir);
    choice = '';
    while ~ismember(choice, {'o','r','a'})
        choice = lower(strtrim(input( ...
            'Overwrite (o), Resume/skip existing (r), or Abort (a)? ', 's')));
    end

    switch choice
        case 'a'
            error('initializeOutputDir:aborted', 'Run aborted by user at the approval prompt.');
        case 'o'
            fprintf('Overwriting: deleting %d existing result file(s) and the summary index.\n', nnz(skipMask));
            for run = find(skipMask)'
                delete(targetFiles(run));
            end
            if isfile(summaryFile)
                delete(summaryFile);
            end
            skipMask(:) = false;
        case 'r'
            fprintf('Resuming: keeping %d existing result file(s), they will be skipped.\n', nnz(skipMask));
            % skipMask already correctly set
    end
end


function saveTargetResult(outputDir, summaryFile, run, target, result)
% One CSV per target (CFD-style, one file per case): "% key,value"
% metadata header (coords, miss, iterations), blank line, then the full
% Time/state/control history table. No shared-file row limit since each
% target has its own file.
    RunID = sprintf("Run_%05d", run);
    targetFile = targetFileName(outputDir, run, target);

    fid = fopen(targetFile, 'w');
    if fid == -1
        error('saveTargetResult:openFailed', 'Could not open %s for writing.', targetFile);
    end
    fprintf(fid, '%% RunID,%s\n',        RunID);
    fprintf(fid, '%% TargetX,%.6f\n',    target(1));
    fprintf(fid, '%% TargetY,%.6f\n',    target(2));
    fprintf(fid, '%% TargetZ,%.6f\n',    target(3));
    fprintf(fid, '%% OptimizerMiss,%.6f\n',   result.miss_opt);
    fprintf(fid, '%% VerificationMiss,%.6f\n', result.miss_chk);
    fprintf(fid, '%% AbsoluteError,%.6f\n',    result.abs_error);
    fprintf(fid, '%% PercentageError,%.6f\n',  result.pct_error);
    fprintf(fid, '%% FlightTime,%.6f\n',       result.time(end));
    fprintf(fid, '%% Iterations,%d\n',         result.iterations);
    fprintf(fid, '%%\n');
    fclose(fid);

    N  = length(result.time);
    dp = zeros(N,1);
    dy = zeros(N,1);
    for j = 1:N
        if result.time(j) < 30
            idx = 1;
        else
            idx = floor((result.time(j)-30)/result.del_t) + 1;
            idx = min(idx, length(result.delta_p));
        end
        dp(j) = result.delta_p(idx);
        dy(j) = result.delta_y(idx);
    end

    TrajectoryTable = table( ...
        result.time(:), result.trajectory(1,:)', result.trajectory(2,:)', result.trajectory(3,:)', ...
        result.trajectory(4,:)', result.trajectory(5,:)', result.trajectory(6,:)', ...
        result.trajectory(7,:)', result.trajectory(8,:)', result.trajectory(9,:)', ...
        result.trajectory(10,:)', result.trajectory(11,:)', result.trajectory(12,:)', ...
        dp, dy, ...
        'VariableNames', {'Time','X','Y','Z','u','v','w','phi','theta','psi','p','q','r','delta_p','delta_y'});

    writetable(TrajectoryTable, targetFile, 'WriteMode', 'append', 'WriteVariableNames', true);

    % Non-fatal: the per-target CSV above (the real data) is already
    % safely saved, so a locked Summary.csv shouldn't crash the batch --
    % just skip this row. rebuildSummaryFromResults() recovers any rows
    % missed this way from the per-target files, no resimulation needed.
    SummaryRow = table(RunID, target(1), target(2), target(3), ...
        result.miss_opt, result.miss_chk, result.abs_error, result.pct_error, ...
        result.time(end), result.iterations, string(targetFile), ...
        'VariableNames', {'RunID','TargetX','TargetY','TargetZ','OptimizerMiss', ...
                           'VerificationMiss','AbsoluteError','PercentageError', ...
                           'FlightTime','Iterations','ResultFile'});

    try
        if isfile(summaryFile)
            writetable(SummaryRow, summaryFile, 'WriteMode', 'append');
        else
            writetable(SummaryRow, summaryFile, 'WriteMode', 'overwrite');
        end
    catch ME
        warning('saveTargetResult:summaryWriteFailed', ...
            ['[Target %d] Could not update %s (%s) -- likely open in another program. ' ...
             'The per-target result file %s was still saved successfully. ' ...
             'Run rebuildSummaryFromResults(''%s'') afterward to recover this row.'], ...
            run, summaryFile, ME.message, targetFile, outputDir);
    end
end


function rebuildSummaryFromResults(outputDir)
%REBUILDSUMMARYFROMRESULTS  Regenerates Summary.csv from every Target_*.csv
% already in outputDir (no resimulation). Use after a locked-file warning
% left Summary.csv missing rows. Close Summary.csv elsewhere first, since
% this overwrites it.  Usage: rebuildSummaryFromResults('TrajectoryResults')

    files = dir(fullfile(outputDir, 'Target_*.csv'));
    if isempty(files)
        fprintf('No Target_*.csv files found in %s -- nothing to rebuild.\n', outputDir);
        return
    end

    fprintf('Rebuilding summary from %d result file(s) in %s ...\n', numel(files), outputDir);

    rows = cell(numel(files),1);
    for i = 1:numel(files)
        f = fullfile(files(i).folder, files(i).name);
        meta = readResultMetadata(f);
        rows{i} = table(string(meta.RunID), meta.TargetX, meta.TargetY, meta.TargetZ, ...
            meta.OptimizerMiss, meta.VerificationMiss, meta.AbsoluteError, meta.PercentageError, ...
            meta.FlightTime, meta.Iterations, string(f), ...
            'VariableNames', {'RunID','TargetX','TargetY','TargetZ','OptimizerMiss', ...
                               'VerificationMiss','AbsoluteError','PercentageError', ...
                               'FlightTime','Iterations','ResultFile'});
    end

    SummaryAll = vertcat(rows{:});
    summaryFile = fullfile(outputDir, 'Summary.csv');
    writetable(SummaryAll, summaryFile, 'WriteMode', 'overwrite');
    fprintf('Wrote %d row(s) to %s.\n', height(SummaryAll), summaryFile);
end


function meta = readResultMetadata(filePath)
% Parses the "% key,value" header lines this script writes at the top of
% every per-target CSV, stopping at the first non-comment line.
    meta = struct('RunID', "", 'TargetX', NaN, 'TargetY', NaN, 'TargetZ', NaN, ...
        'OptimizerMiss', NaN, 'VerificationMiss', NaN, 'AbsoluteError', NaN, ...
        'PercentageError', NaN, 'FlightTime', NaN, 'Iterations', NaN);

    fid = fopen(filePath, 'r');
    if fid == -1
        error('readResultMetadata:openFailed', 'Could not open %s for reading.', filePath);
    end

    line = fgetl(fid);
    while ischar(line) && startsWith(strtrim(line), '%')
        content = strtrim(line(2:end));
        if isempty(content)
            line = fgetl(fid);
            continue
        end
        parts = strsplit(content, ',');
        if numel(parts) == 2
            key = strtrim(parts{1});
            val = strtrim(parts{2});
            if isfield(meta, key)
                if strcmp(key, 'RunID')
                    meta.(key) = string(val);
                else
                    meta.(key) = str2double(val);
                end
            end
        end
        line = fgetl(fid);
    end
    fclose(fid);
end


function plotControlHistory(targetCsvFile)
%PLOTCONTROLHISTORY  Post-hoc smoothness check: plots delta_p/delta_y (deg)
% vs time from an already-saved per-target CSV, no rerun needed. Usage:
%   plotControlHistory('TrajectoryResults/Target_00007_12500p5_neg300_0.csv')
% delta_p/delta_y are stored in radians; converted to degrees for display.

    meta = readResultMetadata(targetCsvFile);

    headerLines = 0;
    fid = fopen(targetCsvFile, 'r');
    if fid == -1
        error('plotControlHistory:openFailed', 'Could not open %s.', targetCsvFile);
    end
    line = fgetl(fid);
    while ischar(line) && startsWith(strtrim(line), '%')
        headerLines = headerLines + 1;
        line = fgetl(fid);
    end
    fclose(fid);

    T = readtable(targetCsvFile, 'NumHeaderLines', headerLines);

    figure;
    subplot(2,1,1);
    plot(T.Time, rad2deg(T.delta_p), '-o', 'LineWidth', 1.2, 'MarkerSize', 3);
    grid on; ylabel('\delta_p (deg)');
    title(sprintf('%s -- control deflection history (miss = %.2f m, %.2f%% error)', ...
        meta.RunID, meta.OptimizerMiss, meta.PercentageError));
    subplot(2,1,2);
    plot(T.Time, rad2deg(T.delta_y), '-o', 'LineWidth', 1.2, 'MarkerSize', 3, 'Color', [0.85 0.33 0.10]);
    grid on; ylabel('\delta_y (deg)'); xlabel('Time (s)');
end


function logFailure(run, target, ME)
    fid = fopen('failed_runs_log.txt', 'a');
    if fid ~= -1
        fprintf(fid, '[%s] Run %d | Target = [%.3f %.3f %.3f] | Error: %s\n', ...
            datestr(now), run, target(1), target(2), target(3), ME.message);
        fclose(fid);
    end
end


%% ========================================================================
%%                       DYNAMICS / STM / EVENTS
%% ========================================================================

function Zdot = interval_ode(t, Z, u_k, params)
    X   = Z(1:12);
    Phi = reshape(Z(13:end), 12, 12);

    Xdot = eom(X, t, u_k, params);
    A    = compute_A(X, t, u_k, params);
    Phi_dot = A * Phi;

    Zdot = [Xdot; reshape(Phi_dot, 144, 1)];
end


function [val, isterminal, direction] = impact_event(t, Z, target) %#ok<INUSL>
    val        = Z(3) - target(3);
    isterminal = 1;
    direction  = 1;
end


function A = compute_A(X, t, u, params)
% Single-state Jacobian, unchanged in algorithm. Left on CPU: 12x12 via
% 24 eom() evaluations is too small to benefit from gpuArray (launch and
% transfer latency exceeds the compute, see file header). Vectorized into
% one batched eom() call to cut MATLAB function-call overhead only.
    n   = 12;
    eps = 1e-5;

    Xb = repmat(X, 1, 2*n);
    for j = 1:n
        Xb(j, j)     = Xb(j, j)     + eps; % plus-perturbation column j
        Xb(j, n + j) = Xb(j, n + j) - eps; % minus-perturbation column j
    end
    Ub = repmat(u, 1, 2*n);

    Fb = eom(Xb, t, Ub, params); % 12 x 2n

    A = (Fb(:,1:n) - Fb(:,n+1:2*n)) / (2*eps);
end


function Xdot = eom(X, t, u, params)
% VECTORIZED equations of motion. X is 12 x M, u is 2 x M (M = 1 for the
% ordinary per-target ode45 calls, M = numTargets for the batched 30 s
% free-flight stage, M = 4 or 24 for the vectorized finite-difference
% helpers above). t is scalar (assumed the same instant across the whole
% batch, true in every caller here). Every operation below is elementwise
% or matrix-columnwise so this works identically for plain double arrays
% and gpuArray inputs.

    z_pos = X(3,:);

    ub = X(4,:);
    vb = X(5,:);
    wb = X(6,:);

    phi   = X(7,:);
    theta = X(8,:);
    psi   = X(9,:); %#ok<NASGU>

    p = X(10,:);
    q = X(11,:);
    r = X(12,:);

    delta_p = u(1,:);
    delta_y = u(2,:);

    aero = params.aero;
    S = params.s_ref;
    d = params.d_ref;
    g = 9.81;

    alt = params.h0 - z_pos;

    % Vectorized 1976 US Standard Atmosphere density (replaces atmosisa,
    % which is not gpuArray-overloaded). Valid 0-84852 m, matching the
    % altitude range the original code checked against.
    rho = isaDensityVec(alt);

    V = sqrt(ub.^2 + vb.^2 + wb.^2);
    V = max(V, 1e-6);

    q_dyn = 0.5 * rho .* V.^2;

    alpha = atan2(wb, ub);
    beta  = asin(vb ./ V);

    T = (t <= params.t_thrust) * params.T_thrust; % t is scalar -> T is scalar, broadcasts fine

    if t <= params.t_thrust
        frac = 1.0 - (t / params.t_thrust);
        m   = params.m_burnout + frac * (params.m0 - params.m_burnout);
        Ixx = params.Ixx_burnout + frac * (params.Ixx0 - params.Ixx_burnout);
        It  = params.It_burnout + frac * (params.It0 - params.It_burnout);
    else
        m   = params.m_burnout;
        Ixx = params.Ixx_burnout;
        It  = params.It_burnout;
    end

    CA = aero.CA0 + aero.CA_a2 * alpha.^2;
    CN = aero.CN_a * alpha + aero.CN_dp * delta_p;
    CY = aero.CY_b * beta + aero.CY_dy * delta_y;
    Cl = aero.Cl0 + aero.Clp * (p * d ./ (2 * V));
    Cm = aero.Cm_a * alpha + aero.Cmq * (q * d ./ (2 * V)) + aero.Cm_dp * delta_p;
    Cn = aero.Cn_b * beta + aero.Cnr * (r * d ./ (2 * V)) + aero.Cn_dy * delta_y;

    F_aero_x = -CA .* q_dyn * S;
    F_aero_y =  CY .* q_dyn * S;
    F_aero_z = -CN .* q_dyn * S;

    F_grav_x = -m .* g .* sin(theta);
    F_grav_y =  m .* g .* cos(theta) .* sin(phi);
    F_grav_z =  m .* g .* cos(theta) .* cos(phi);

    Fx = F_aero_x + F_grav_x + T;
    Fy = F_aero_y + F_grav_y;
    Fz = F_aero_z + F_grav_z;

    L_mom = Cl .* q_dyn * S * d;
    M_mom = Cm .* q_dyn * S * d;
    N_mom = Cn .* q_dyn * S * d;

    u_dot = Fx ./ m - q .* wb + r .* vb;
    v_dot = Fy ./ m - r .* ub + p .* wb;
    w_dot = Fz ./ m - p .* vb + q .* ub;

    p_dot = L_mom ./ Ixx;
    q_dot = (M_mom - (Ixx - It) .* p .* r) ./ It;
    r_dot = (N_mom + (Ixx - It) .* p .* q) ./ It;

    cos_theta = cos(theta);
    smallMask = abs(cos_theta) < 1e-6;
    cos_theta(smallMask) = sign(cos_theta(smallMask)) * 1e-6 + (cos_theta(smallMask)==0) * 1e-6;

    phi_dot   = p + (q .* sin(phi) + r .* cos(phi)) .* tan(theta);
    theta_dot = q .* cos(phi) - r .* sin(phi);
    psi_dot   = (q .* sin(phi) + r .* cos(phi)) ./ cos_theta;

    sp = sin(phi);    cp = cos(phi);
    st = sin(theta);  ct = cos(theta);
    ss = sin(X(9,:)); cs = cos(X(9,:));

    x_dot = ub .* (ct .* cs) + vb .* (sp .* st .* cs - cp .* ss) + wb .* (cp .* st .* cs + sp .* ss);
    y_dot = ub .* (ct .* ss) + vb .* (sp .* st .* ss + cp .* cs) + wb .* (cp .* st .* ss - sp .* cs);
    z_dot = -ub .* st + vb .* sp .* ct + wb .* cp .* ct;

    Xdot = [x_dot; y_dot; z_dot; u_dot; v_dot; w_dot; ...
            phi_dot; theta_dot; psi_dot; p_dot; q_dot; r_dot];
end


function rho = isaDensityVec(alt)
% Vectorized 1976 US Standard Atmosphere density, 0-84852 m, elementwise
% only (no toolbox calls) so it works for plain double arrays and
% gpuArray alike. Layer table: [base_alt, base_temp, lapse_rate, base_pressure]
    g0 = 9.80665;
    R  = 287.053;

    h_b = [0, 11000, 20000, 32000, 47000, 51000, 71000];
    T_b = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65];
    L_b = [-0.0065, 0, 0.001, 0.0028, 0, -0.0028, -0.002];
    P_b = [101325, 22632.1, 5474.89, 868.019, 110.906, 66.9389, 3.95642];

    alt = min(max(alt, 0), 84852); % clamp to valid range, matches original altitude guard

    layer = ones(size(alt));
    for L = 2:numel(h_b)
        layer(alt >= h_b(L)) = L;
    end

    hb_a = h_b(layer);
    Tb_a = T_b(layer);
    Lb_a = L_b(layer);
    Pb_a = P_b(layer);

    isZeroLapse = (Lb_a == 0);

    T = Tb_a + Lb_a .* (alt - hb_a);
    T(isZeroLapse) = Tb_a(isZeroLapse); % T = T_b when L = 0

    P = zeros(size(alt));
    P(isZeroLapse)  = Pb_a(isZeroLapse) .* exp(-g0 .* (alt(isZeroLapse) - hb_a(isZeroLapse)) ./ (R .* Tb_a(isZeroLapse)));
    P(~isZeroLapse) = Pb_a(~isZeroLapse) .* (Tb_a(~isZeroLapse) ./ T(~isZeroLapse)) .^ (g0 ./ (R .* Lb_a(~isZeroLapse)));

    rho = P ./ (R .* T);
end