function export_for_rust(nfrms)
%% export_for_rust: one-click export of HQ.mat for the Rust tool
% Open this file in MATLAB and press the green Run button.
%
% The Rust tool cannot read HQ.mat: its neural nets and PCA models are
% MATLAB objects. This script writes them once into rust/export as plain
% numbers [JSON + binary], so the Rust segmentation can use them.
%
% It also runs the MATLAB segmentation on the first frames of the first
% seedling of the sample set chosen in hypoquantyl_parameters_script.m and
% saves every intermediate step. The Rust port is checked against these
% numbers, so please push the rust/export folder to the rust branch
% afterwards:
%   git add rust/export
%   git commit -m "Model export"
%   git push
%
% Input:
%   nfrms: frames to save as references [default 3]
%
% Output, in rust/export:
%   models.json + models.bin:       the models and parameters from HQ.mat
%   reference.json + reference.bin: MATLAB results for the first frames
%
% Nothing outside the HypoQuantyl folder is changed, apart from the
% hqinputs files the parameters script always writes. To undo, delete
% rust/export.

if nargin < 1; nfrms = 3; end
ttl = 'Export for Rust';

try
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    addpath(genpath(hqdir));
    xdir = fullfile(hqdir, 'rust', 'export');
    if ~isfolder(xdir); mkdir(xdir); end

    %% 1) Parameters and models, as HypoQuantyl.m loads them
    fprintf('Reading hypoquantyl_parameters_script...\n');
    run(fullfile(hqdir, 'hypoquantyl_parameters_script.m'));
    hqinn = fullfile(path_to_data, hqnm);
    if ~isfile(hqinn)
        error('export:hq', 'Could not find %s\nSet path_to_data in hypoquantyl_parameters_script.m', hqinn);
    end
    fprintf('Loading %s...\n', hqinn);
    hq = load(hqinn);
    hq = hq.HQ;
    H  = struct();
    for g = fieldnames(hq)'
        for f = fieldnames(hq.(g{1}))'
            H.(f{1}) = hq.(g{1}).(f{1});
        end
    end

    % Number of PCs the smoothing steps use, so enough eigenvectors are saved
    kmin = 0;
    if isfield(H, 'cpredict')
        cw = handleWorkspace(H.cpredict);
        for n = {'npxy' , 'npw'}
            if isfield(cw, n{1}) && ~isempty(cw.(n{1}))
                kmin = max([kmin , cw.(n{1})(:)']);
            end
        end
    end

    %% 2) Models
    fprintf('Writing models [this takes a minute]...\n');
    mdl = struct('version', 1, 'matlab', version, 'created', datestr(now, 31));
    fid = openBin(fullfile(xdir, 'models.bin'));
    cbin = onCleanup(@() closeIf(fid));
    E = struct();
    for f = fieldnames(H)'
        fprintf('  %s [%s]\n', f{1}, class(H.(f{1})));
        E.(f{1}) = toPortable(H.(f{1}), fid, fieldnames(H), kmin, 0);
    end
    mdl.hq = E;

    % Settings from the parameters script that segmentation uses
    pnames = {'nopts' , 'flp' , 'keepBoth' , 'path2subs' , 'dsz' , 'smth' , ...
        'npts' , 'hlng' , 'mth' , 'vmth' , 'pix_per_mm' , 'frm_per_hr' , ...
        'npcts' , 'dsk' , 'dres' , 'symin' , 'symax'};
    [P , Pv] = deal(struct());
    for n = pnames
        if exist(n{1}, 'var')
            Pv.(n{1}) = eval(n{1});
            P.(n{1})  = toPortable(Pv.(n{1}), fid, {}, 0, 0);
        end
    end
    mdl.params = P;
    fclose(fid);
    clear cbin;
    writeJson(fullfile(xdir, 'models.json'), mdl);
    fprintf('Models written to %s\n', xdir);

    %% 3) Reference results for the first frames
    fprintf('Finding seedlings in the sample images...\n');
    cinn = firstFolder(pprintf(sprintf('%s%s%s', path_to_data, filesep, tset)));
    ginn = firstFolder(pprintf(sprintf('%s%s%s', cinn.folder, filesep, cinn.name)));
    ex   = imagePreprocessor(ginn.folder, ginn.name, mth, 0, toExclude, ...
        0, 0, vmth, {'HYPOCOTYLLENGTH' , hlng}, 0);
    gens = ex.combineGenotypes;
    gen  = gens(1);
    sdl  = gen.getSeedling(1);
    hyp  = sdl.MyHypocotyl;
    nfrms = min(nfrms, hyp.Lifetime);

    mbuf = H.mbuf; abuf = H.abuf; scl = H.scl;
    fid  = openBin(fullfile(xdir, 'reference.bin'));
    cbin = onCleanup(@() closeIf(fid)); %#ok<NASGU>
    sa   = segArgs(H, Pv);
    R    = struct('version', 1, 'genotype', gen.GenotypeName, ...
        'seedlings', numel(gen.getSeedling));
    % The Rust tool samples images as the compiled ba_interp2_c does; MATLAB's
    % interp2 fallback treats image borders differently
    R.mex = false;
    try
        ba_interp2_c(magic(4), 2.5, 2.5, 'linear');
        R.mex = true;
    catch err
        fprintf(2, ['\nba_interp2_c cannot be used [%s].\nThe reference ' ...
            'frames use interp2 instead, so they will differ a little from ' ...
            'Rust at image borders.\n\n'], err.message);
    end
    frms = cell(nfrms, 1);
    for frm = 1 : nfrms
        fprintf('Reference frame %d of %d\n', frm, nfrms);
        F    = struct('frame', frm);
        gbox = sdl.getCropBox(frm, mbuf);
        ubox = hyp.getCropBox(frm, 'upper', mbuf, abuf, scl);
        lbox = hyp.getCropBox(frm, 'lower', mbuf, abuf, scl);
        F.gbox = bin(gbox, fid);
        F.ubox = bin(ubox, fid);
        F.lbox = bin(lbox, fid);
        simg   = sdl.getImage(frm, 'gray', mbuf);
        uimg   = hyp.getImage(frm, 'gray', 'upper', [], mbuf, abuf, scl);
        lmsk   = hyp.getImage(frm, 'bw', 'lower', [], mbuf, abuf, scl);
        limg   = hyp.getImage(frm, 'gray', 'lower', [], mbuf, abuf, scl);
        F.simg = bin(simg, fid);
        F.uimg = bin(uimg, fid);
        F.lmsk = bin(lmsk, fid);
        F.limg = bin(limg, fid);
        try
            F.full = bin(gen.getImage(frm, 'gray'), fid);
        catch
        end

        % Every step of the upper segmentation, original and flipped
        F.upper = struct('original', captureUpper(uimg, H, fid), ...
            'flipped', captureUpper(fliplr(uimg), H, fid));

        % The whole segmentation as hypocotylSegmenter runs it
        try
            out = segmentFullHypocotyl(uimg, lmsk, sa{:}, ...
                'Frame', frm, 'GenotypeName', gen.GenotypeName, ...
                'GenotypeIndex', 1, 'SeedlingIndex', 1);
            S = struct('toFlip', double(out.info.toFlip), ...
                'isgood', double(out.isgood));
            for k = {'init' , 'opt' , 'flp'}
                if ~isempty(out.uhyp.(k{1}))
                    S.(k{1}) = struct('c', bin(out.uhyp.(k{1}).c, fid), ...
                        'm', bin(out.uhyp.(k{1}).m, fid), ...
                        'z', bin(out.uhyp.(k{1}).z, fid), ...
                        'b', bin(out.uhyp.(k{1}).b, fid), ...
                        'g', bin(out.uhyp.(k{1}).g, fid));
                end
            end
            S.lower = struct('c', bin(out.lhyp.c, fid), 'm', bin(out.lhyp.m, fid));
            F.segment = S;

            % Inputs to tracking
            [gm , gc] = getDomainInputs_remote(simg, uimg, limg, gbox, ...
                ubox, lbox, 0, ...
                'hcupp', out.uhyp.init.c, 'hmupp', out.uhyp.init.m, ...
                'hclow', out.lhyp.c, 'hmlow', out.lhyp.m, ...
                'slens', H.slens, 'npts', npts);
            F.midline = bin(gm, fid);
            F.contour = bin(gc, fid);
        catch err
            F.segmentError = err.getReport('basic');
            fprintf(2, '%s\n', F.segmentError);
        end
        frms{frm} = F;
    end
    R.frames = frms;
    fclose(fid);
    clear cbin;
    writeJson(fullfile(xdir, 'reference.json'), R);

    msg = {'Done. Files written to:', xdir, '', ...
        'Please push them to the rust branch:', ...
        '  git add rust/export', '  git commit -m "Model export"', '  git push'};
    fprintf('%s\n', msg{:});
    uiwait(msgbox(msg, ttl, 'modal'));
catch err
    fprintf(2, '%s\n', err.getReport);
    uiwait(errordlg({'The export stopped with an error:', '', err.message, '', ...
        'Details are in the Command Window.'}, ttl, 'modal'));
end
end

% ---------------------------------------------------------------------------- %
function U = captureUpper(img, H, fid)
%% captureUpper: every intermediate step of predictFromImage
U = struct();
try
    U.input = bin(img, fid);
    if isfield(H, 'href') && ~isempty(H.href)
        img = normalizeImageWithHistogram(img, H.href.Data, H.href.Tag, ...
            H.href.NumBins);
    end
    img     = double(img);
    U.image = bin(img, fid);

    % B-Vector
    isz    = size(img,1);
    wrows  = isz - 10 : isz;
    bvec   = H.bpredict(img, wrows, 0);
    U.bvec = bin(bvec, fid);

    % Z-Vector
    [zn , zs] = H.zpredict(img, 0);
    U.zscores = bin(zs, fid);
    U.znorm   = bin(zn, fid);
    zpre      = [zn(:,1:2) + bvec , zn(:,3:end)];
    U.zvec    = bin(zpre, fid);

    % Contour, step by step as displacementWindowPredictor does it
    cw = handleWorkspace(H.cpredict);
    [scls , doms , dszs] = setupParams('myShps', cw.myShps, ...
        'zoomLvl', cw.zoomLvl);
    Nd    = cw.Nd;
    nitrs = numel(fieldnames(Nd));
    nsplt = round(size(cw.pdw.InputData,2) / 2);
    npxy  = fieldOr(cw, 'npxy', []);
    npw   = fieldOr(cw, 'npw', []);
    toFix = fieldOr(cw, 'toFix', 0);
    itrs  = cell(nitrs, 1);
    for itr = 1 : nitrs
        I = struct();
        if itr == 1
            z = zpre;
        else
            cpre = prepareTargets(cpre, nsplt);
            z    = curve2framebundle(cpre(:,1:2));
        end
        ptch = sampleCorePatches(img, z, scls, doms, dszs, 0);
        if itr <= 2; I.patches = bin(ptch, fid); end
        I.zvec = bin(z, fid);
        pprj   = pcaProject(ptch, cw.pdp.EigVecs{itr}, ...
            cw.pdp.MeanVals{itr}, 'sim2scr');
        I.projected = bin(pprj, fid);
        dtmp = Nd.(sprintf('N%d', itr))(pprj')';
        I.dvec = bin(dtmp, fid);
        if size(dtmp,2) == 2; dtmp = [dtmp , ones(size(dtmp,1), 1)]; end
        cpre = computeTargets(dtmp, z, 0, 0);
        I.targets = bin(cpre, fid);
        cpre = wholeSmoothing(cpre, [cw.pdx , cw.pdy], npxy);
        I.whole = bin(cpre, fid);
        cpre = localSmoothing(cpre, nsplt, cw.pdw, npw);
        I.local = bin(cpre, fid);
        if toFix
            tmp        = straightenSegment(cpre(:,1:2), cw.seg_lengths, 1);
            tmp(:,3,:) = 1;
            cpre       = tmp;
        end
        itrs{itr} = I;
    end
    U.iterations = itrs;
    cpre = cpre(:,1:2);
    if ~all(cpre(1,:) == cpre(end,:)); cpre = [cpre ; cpre(1,:)]; end
    U.contour = bin(cpre, fid);

    % The same through the handle, to confirm the steps above
    U.contourHandle = bin(H.cpredict(img, zpre), fid);

    % Midline and score
    mline   = H.mline(cpre);
    U.mline = bin(mline, fid);
    mw      = handleWorkspace(H.mscore);
    patch   = mw.msample(img, mline);
    U.mpatch = bin(patch, fid);
    scrs     = mw.mcnv(patch);
    U.mscores = bin(scrs, fid);
    U.score   = bin(mw.mgrade(scrs), fid);
    U.scoreHandle = bin(H.mscore(img, mline), fid);
catch err
    U.error = err.getReport('basic');
    fprintf(2, 'captureUpper: %s\n', U.error);
end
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

% ---------------------------------------------------------------------------- %
function v = toPortable(x, fid, top, kmin, depth)
%% toPortable: convert a MATLAB value into JSON-friendly structs
% Numbers go to the binary file; JSON keeps their size and offset.
if depth > 8; v = struct('type', 'skipped', 'reason', 'too deep'); return; end
if isa(x, 'SeriesNetwork') || isa(x, 'DAGNetwork')
    v = cnnExport(x, fid);
elseif isa(x, 'network')
    v = fitnetExport(x, fid);
elseif isa(x, 'PcaJB')
    v = pcaExport(x, fid, kmin);
elseif isa(x, 'function_handle')
    v = struct('type', 'handle', 'text', func2str(x));
    ws = handleWorkspace(x);
    w  = struct();
    for f = fieldnames(ws)'
        n = f{1};
        if any(strcmp(n, top))
            w.(n) = struct('type', 'ref', 'name', n);
        else
            w.(n) = toPortable(ws.(n), fid, top, kmin, depth + 1);
        end
    end
    v.workspace = w;
elseif isnumeric(x) || islogical(x)
    v = bin(x, fid);
elseif ischar(x) || isstring(x)
    v = struct('type', 'text', 'value', char(x));
elseif isstruct(x)
    if numel(x) ~= 1
        items = arrayfun(@(s) toPortable(s, fid, top, kmin, depth + 1), x, ...
            'UniformOutput', 0);
        v = struct('type', 'structarray');
        v.size  = size(x);
        v.items = items(:);
    else
        v = struct('type', 'struct');
        for f = fieldnames(x)'
            n = f{1};
            if strcmp(n, 'InputData')
                v.(n) = struct('type', 'size', 'size', size(x.(n)));
            else
                v.(n) = toPortable(x.(n), fid, top, kmin, depth + 1);
            end
        end
    end
elseif iscell(x)
    items = cellfun(@(c) toPortable(c, fid, top, kmin, depth + 1), x, ...
        'UniformOutput', 0);
    v = struct('type', 'cell');
    v.size  = size(x);
    v.items = items(:);
else
    v = struct('type', 'unsupported', 'class', class(x));
end
end

function v = bin(x, fid)
%% bin: write numbers [column-major float64] and describe them
if isstruct(x) || iscell(x) || isa(x, 'function_handle')
    v = toPortable(x, fid, {}, 0, 0);
    return;
end
x = double(x);
v = struct('type', 'mat', 'size', size(x), 'offset', ftell(fid) / 8, ...
    'value', []);
if numel(x) <= 16; v.value = x; end % small values readable in the JSON
fwrite(fid, x(:), 'float64');
end

function v = cnnExport(net, fid)
%% cnnExport: layers of a convolutional network
L = net.Layers;
layers = cell(numel(L), 1);
for i = 1 : numel(L)
    l = L(i);
    s = struct('class', class(l), 'name', l.Name);
    if isa(l, 'nnet.cnn.layer.ImageInputLayer')
        s.type          = 'input';
        s.inputSize     = l.InputSize;
        s.normalization = char(l.Normalization);
        if ~strcmpi(s.normalization, 'none')
            try s.mean = bin(l.Mean, fid); catch; end
            try s.std  = bin(l.StandardDeviation, fid); catch; end
            try s.min  = bin(l.Min, fid); catch; end
            try s.max  = bin(l.Max, fid); catch; end
        end
    elseif isa(l, 'nnet.cnn.layer.Convolution2DLayer')
        W = l.Weights;
        s.type     = 'conv';
        s.weights  = bin(W, fid);
        s.wsize    = [size(W,1) , size(W,2) , size(W,3) , size(W,4)];
        s.bias     = bin(l.Bias, fid);
        s.stride   = l.Stride;
        s.dilation = l.DilationFactor;
        s.padding  = l.PaddingSize; % [top bottom left right]
        try s.paddingValue = l.PaddingValue; catch; s.paddingValue = 0; end
    elseif isa(l, 'nnet.cnn.layer.BatchNormalizationLayer')
        s.type     = 'batchnorm';
        s.mean     = bin(l.TrainedMean, fid);
        s.variance = bin(l.TrainedVariance, fid);
        s.offset   = bin(l.Offset, fid);
        s.scale    = bin(l.Scale, fid);
        s.epsilon  = l.Epsilon;
    elseif isa(l, 'nnet.cnn.layer.ReLULayer')
        s.type = 'relu';
    elseif isa(l, 'nnet.cnn.layer.LeakyReLULayer')
        s.type  = 'leakyrelu';
        s.scale = l.Scale;
    elseif isa(l, 'nnet.cnn.layer.MaxPooling2DLayer')
        s.type     = 'maxpool';
        s.poolSize = l.PoolSize;
        s.stride   = l.Stride;
        s.padding  = l.PaddingSize;
    elseif isa(l, 'nnet.cnn.layer.AveragePooling2DLayer')
        s.type     = 'avgpool';
        s.poolSize = l.PoolSize;
        s.stride   = l.Stride;
        s.padding  = l.PaddingSize;
    elseif isa(l, 'nnet.cnn.layer.DropoutLayer')
        s.type = 'dropout';
    elseif isa(l, 'nnet.cnn.layer.FullyConnectedLayer')
        s.type    = 'fc';
        s.weights = bin(l.Weights, fid);
        s.bias    = bin(l.Bias, fid);
    elseif isa(l, 'nnet.cnn.layer.RegressionOutputLayer')
        s.type = 'regression';
    else
        s.type = 'unsupported';
    end
    layers{i} = s;
end
v = struct('type', 'cnn', 'class', class(net));
v.layers = layers;
if isa(net, 'DAGNetwork')
    try v.connections = table2cell(net.Connections); catch; end
end
end

function v = fitnetExport(net, fid)
%% fitnetExport: weights, transfer functions and processing of a shallow net
n = net.numLayers;
layers = cell(n, 1);
for i = 1 : n
    s = struct('transfer', net.layers{i}.transferFcn);
    if i == 1; W = net.IW{1,1}; else; W = net.LW{i,i-1}; end
    s.weights = bin(W, fid);
    s.bias    = bin(net.b{i}, fid);
    layers{i} = s;
end
chain = isequal(logical(net.layerConnect), logical(diag(true(1, n-1), -1))) ...
    && net.numInputs == 1 && all(net.biasConnect);
oi = find(net.outputConnect, 1);
v = struct('type', 'fitnet', 'chain', chain, 'numLayers', n);
v.layers  = layers;
v.input   = procExport(net.inputs{1}.processFcns, ...
    net.inputs{1}.processSettings, fid);
v.output  = procExport(net.outputs{oi}.processFcns, ...
    net.outputs{oi}.processSettings, fid);
end

function p = procExport(fcns, sets, fid)
%% procExport: input or output processing steps of a shallow net
p = cell(numel(fcns), 1);
for k = 1 : numel(fcns)
    st = sets{k};
    s  = struct('fcn', fcns{k});
    switch fcns{k}
        case 'mapminmax'
            s.xoffset = bin(st.xoffset, fid);
            s.gain    = bin(st.gain, fid);
            s.ymin    = st.ymin;
        case 'mapstd'
            s.xoffset = bin(st.xoffset, fid);
            s.gain    = bin(st.gain, fid);
            s.yoffset = st.yoffset;
        case 'removeconstantrows'
            s.keep  = bin(st.keep, fid);
            s.remove = bin(st.remove, fid);
            s.value = bin(st.value, fid);
            s.xrows = st.xrows;
        otherwise
            s.unsupported = true;
    end
    p{k} = s;
end
end

function v = pcaExport(p, fid, kmin)
%% pcaExport: eigenvectors and means of a PcaJB object
k = min(size(p.InputData, 2), max(p.NumberOfPCs, kmin));
v = struct('type', 'pca', 'numberOfPCs', p.NumberOfPCs, ...
    'inputSize', size(p.InputData), ...
    'zscore', double(~isempty(p.ZScoreNormalize) && p.ZScoreNormalize));
v.eigVecs  = bin(p.EigVecs(k), fid);
v.meanVals = bin(p.MeanVals, fid);
% Training scores: pcaMidline maps contour scores to midline scores with them
try
    v.scores = bin(p.PCAScores(':', k), fid);
catch
end
if v.zscore
    v.mu    = bin(p.getZScoreNorm('Mu'), fid);
    v.sigma = bin(p.getZScoreNorm('Sigma'), fid);
end
end

% ---------------------------------------------------------------------------- %
function ws = handleWorkspace(h)
%% handleWorkspace: variables an anonymous function captured
ws = struct();
f  = functions(h);
if isfield(f, 'workspace') && ~isempty(f.workspace); ws = f.workspace{1}; end
end

function v = fieldOr(s, n, d)
if isstruct(s) && isfield(s, n); v = s.(n); else; v = d; end
end

function fid = openBin(fnm)
fid = fopen(fnm, 'w', 'ieee-le');
if fid < 0; error('export:open', 'Could not write %s', fnm); end
end

function closeIf(fid)
try fclose(fid); catch; end
end

function writeJson(fnm, s)
fid = fopen(fnm, 'w', 'n', 'UTF-8');
if fid < 0; error('export:open', 'Could not write %s', fnm); end
fwrite(fid, jsonencode(s), 'char');
fclose(fid);
end
