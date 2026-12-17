function compare_rust_segmentation(nfrms)
%% compare_rust_segmentation: MATLAB and Rust segmentation side by side
% Open this file in MATLAB and press the green Run button.
%
% Segments the first frames of the first seedling of the sample set chosen
% in hypoquantyl_parameters_script.m twice: with the MATLAB code and with
% the Rust tool. Prints how far apart the results are and how long each
% took. Nothing is saved or changed.
%
% Needs, once: build_rust.m [the tool] and export_for_rust.m [the models].
%
% Input:
%   nfrms: number of frames to compare [default 10]
%
if nargin < 1; nfrms = 10; end
ttl = 'Compare Rust segmentation';
try
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    addpath(genpath(hqdir));

    %% Parameters and models, as HypoQuantyl.m loads them
    run(fullfile(hqdir, 'hypoquantyl_parameters_script.m'));
    hq = load(fullfile(path_to_data, hqnm));
    hq = hq.HQ;
    H  = struct();
    for g = fieldnames(hq)'
        for f = fieldnames(hq.(g{1}))'
            H.(f{1}) = hq.(g{1}).(f{1});
        end
    end
    Pv = struct('nopts', 0, 'dsz', dsz, 'smth', smth, 'npts', npts, ...
        'keepBoth', keepBoth, 'path2subs', path2subs);

    %% Crops of the first frames
    fprintf('Finding seedlings in the sample images...\n');
    cinn = firstFolder(pprintf(sprintf('%s%s%s', path_to_data, filesep, tset)));
    ginn = firstFolder(pprintf(sprintf('%s%s%s', cinn.folder, filesep, cinn.name)));
    ex   = imagePreprocessor(ginn.folder, ginn.name, mth, 0, toExclude, ...
        0, 0, vmth, {'HYPOCOTYLLENGTH' , hlng}, 0);
    gens  = ex.combineGenotypes;
    gen   = gens(1);
    hyp   = gen.getSeedling(1).MyHypocotyl;
    nfrms = min(nfrms, hyp.Lifetime);
    [uimgs , lmsks] = deal(cell(nfrms, 1));
    for frm = 1 : nfrms
        uimgs{frm} = hyp.getImage(frm, 'gray', 'upper', [], H.mbuf, H.abuf, H.scl);
        lmsks{frm} = hyp.getImage(frm, 'bw', 'lower', [], H.mbuf, H.abuf, H.scl);
    end
    info = struct('GenotypeName', gen.GenotypeName, 'GenotypeIndex', 1, ...
        'SeedlingIndex', 1, 'Frame', num2cell(1 : nfrms)');

    %% MATLAB
    fprintf('Segmenting %d frames with MATLAB...\n', nfrms);
    sa = segArgs(H, Pv);
    M  = cell(nfrms, 1);
    tm = tic;
    for frm = 1 : nfrms
        M{frm} = segmentFullHypocotyl(uimgs{frm}, lmsks{frm}, sa{:}, ...
            'Frame', frm, 'GenotypeName', gen.GenotypeName, ...
            'GenotypeIndex', 1, 'SeedlingIndex', 1);
    end
    tm = toc(tm);

    %% Rust
    fprintf('Segmenting %d frames with Rust...\n', nfrms);
    tr = tic;
    R  = hqSegmentRust(uimgs, lmsks, info, 'keepBoth', keepBoth, ...
        'dsz', dsz, 'smth', smth, 'npts', npts);
    tr = toc(tr);

    %% Differences [largest distance between matching points, in pixels]
    fprintf('\n%5s | %9s | %9s | %9s | %9s | %9s | %15s\n', 'frame', 'flip M/R', ...
        'upper c', 'upper m', 'lower c', 'lower m', 'score M / R');
    worst = 0;
    nflp  = 0;
    for frm = 1 : nfrms
        m = M{frm};
        r = R{frm};
        fm = m.info.toFlip;
        fr = r.info.toFlip;
        if ~isequal(fm, fr); nflp = nflp + 1; end
        d  = [maxdist(m.uhyp.init.c, r.uhyp.init.c), maxdist(m.uhyp.init.m, r.uhyp.init.m), ...
            maxdist(m.lhyp.c, r.lhyp.c), maxdist(m.lhyp.m, r.lhyp.m)];
        if isequal(fm, fr); worst = max([worst , d]); end
        fprintf('%5d | %4s/%-4s | %9.3f | %9.3f | %9.3f | %9.3f | %7.3f/%-7.3f\n', ...
            frm, yn(fm), yn(fr), d, num(m.uhyp.init.g), num(r.uhyp.init.g));
    end
    msg = {sprintf('%d frames: MATLAB %.1f s, Rust %.1f s [%.0fx faster].', ...
        nfrms, tm, tr, tm / max(tr, eps)), ...
        sprintf('Direction differs in %d frame(s).', nflp), ...
        sprintf('Largest distance elsewhere: %.3f pixels.', worst), '', ...
        'Rust results are close to MATLAB, not identical [single-precision', ...
        'networks]. Differences under a pixel are expected.'};
    fprintf('\n%s\n', msg{:});
    uiwait(msgbox(msg, ttl, 'modal'));
catch err
    fprintf(2, '%s\n', err.getReport);
    uiwait(errordlg({'The comparison stopped with an error:', '', err.message, '', ...
        'Details are in the Command Window.'}, ttl, 'modal'));
end
end

function d = maxdist(a, b)
%% maxdist: largest distance between matching points [NaN if not comparable]
if isempty(a) || isempty(b) || ~isequal(size(a), size(b))
    d = NaN;
else
    d = max(sqrt(sum((a(:, 1:2) - b(:, 1:2)) .^ 2, 2)));
end
end

function s = yn(x)
if isempty(x); s = '-'; elseif x; s = 'yes'; else; s = 'no'; end
end

function x = num(x)
if isempty(x); x = NaN; end
end

function v = fieldOr(s, n, d)
if isstruct(s) && isfield(s, n); v = s.(n); else; v = d; end
end

function a = segArgs(H, P)
%% segArgs: options hypocotylSegmenter passes to segmentFullHypocotyl
g = @(n, d) fieldOr(H, n, d);
p = @(n, d) fieldOr(P, n, d);
a = {'Nb', g('Nb', []), 'Nz', g('Nz', []), 'pz', g('pz', []), ...
    'Nd', g('Nd', []), 'pdp', g('pdp', []), 'pdx', g('pdx', []), ...
    'pdy', g('pdy', []), 'pdw', g('pdw', []), 'pm', g('pm', []), ...
    'bpredict', g('bpredict', []), 'zpredict', g('zpredict', []), ...
    'cpredict', g('cpredict', []), 'sopt', g('sopt', []), ...
    'mline', g('mline', []), 'mscore', g('mscore', []), ...
    'msample', g('msample', []), 'myShps', g('myShps', [2 , 3 , 4]), ...
    'zoomLvl', g('zoomLvl', [0.5 , 1.5]), 'mpts', g('mpts', 50), ...
    'mmth', g('mmth', 'nate'), 'mparams', g('mparams', [5 , 3 , 0.1]), ...
    'tolfun', g('stolf', 1e-4), 'tolx', g('stolx', 1e-4), ...
    'toFix', g('toFix', 0), 'bwid', g('bwid', [0.1 , 0.1 , 0.1]), ...
    'nopts', p('nopts', 0), 'dsz', p('dsz', 5), 'smth', p('smth', 5), ...
    'npts', p('npts', 151), 'seg_lengths', g('slens', [53 , 52 , 53 , 51]), ...
    'mbuf', g('mbuf', 0), 'scl', g('scl', 1), 'href', g('href', []), ...
    'par', 0, 'vis', 0, 'fidx', 0, 'sav', 0, 'toFlip', [], ...
    'keepBoth', p('keepBoth', 1), 'path2subs', p('path2subs', 2)};
end
