function B = hqBendingRust(mids, pix_per_mm, varargin)
%% hqBendingRust: tip angle and curvature of each seedling, with the Rust tool
% Measures how the hypocotyl bends, from the midline of each frame [the
% midlines HypoQuantyl puts back onto the frames, GMAPS{g}(frm,sdl).m]:
%
%   tip angle: direction of the straight part below the apical hook [from
%              skip_mm to skip_mm + length_mm along the midline from the
%              apex], in degrees from straight up, + when the hypocotyl
%              leans to the 'positive' side of the image; also relative to
%              each seedling's first frame [the bending since the start]
%   curvature: how fast that direction turns along the midline [degrees per
%              mm], at each distance from the apex and in each frame; +
%              when, going up towards the apex, it turns to the 'positive'
%              side
%
% The work runs in rust/private/target/release/hq [hq bending], the same
% code as hq run, built by itself when needed [hqRustExe]. It takes well
% under a second. See rust/README.md, "Bending".
%
% Usage:
%   B = hqBendingRust(mids, pix_per_mm, varargin)
%
% Input:
%   mids: [frames x seedlings] cell of midlines [N x 2, base to apex, in
%         pixels; empty where a frame has none]
%   pix_per_mm: pixels per mm
%   varargin: options [default]
%       tip_angle: measure the tip angle [1]
%       curvature: measure the curvature [1]
%       skip_mm: straight part starts this far below the apex [0.5]
%       length_mm: and is this long [0.5]
%       positive: 'right' or 'left' side of the image is + ['right']
%       smooth_mm: smoothing along the midline before the curvature [0.1]
%       smooth_frames: moving average of the curvature over frames [1: none]
%       points: points along the midline in the curvature maps [200]
%       exclude: seedlings [column numbers of mids] left out of averages [[]]
%       frm_per_hr: hours per frame, for B.hours [0.08333]
%       names: seedling names [{}]
%
% Output:
%   B: struct with
%       params, hours [1 x frames], distance_mm [points x 1],
%       averaged: seedlings in the averages
%       tip_angle, tip_angle_relative: structs with mean, sem, n [1 x frames]
%                                      and per_seedling [seedlings x frames]
%       curvature: struct with mean, sem, n [points x frames] and
%                  per_seedling {seedlings} [points x frames]
%   Values are NaN where a frame has no midline or one too short.

args = parseInputs(varargin{:});
[nfrm , nsdl] = size(mids);

exe  = hqRustExe;
tdir = tempname;
mkdir(tdir);
cln  = onCleanup(@() rmdir(tdir, 's')); %#ok<NASGU>

params = struct('tip_angle', logical(args.tip_angle), ...
    'curvature', logical(args.curvature), 'skip_mm', args.skip_mm, ...
    'length_mm', args.length_mm, 'positive', char(args.positive), ...
    'smooth_mm', args.smooth_mm, 'smooth_frames', args.smooth_frames, ...
    'points', args.points);
sdls = cell(1, nsdl);
for si = 1 : nsdl
    m = cell(nfrm, 1);
    for fi = 1 : nfrm
        mm = mids{fi,si};
        if isempty(mm)
            m{fi} = zeros(0, 2);
        else
            m{fi} = double(mm(:, 1:2));
        end
    end
    nm = sprintf('seedling %d', si);
    if numel(args.names) >= si; nm = char(args.names{si}); end
    sdls{si} = struct('name', nm, 'exclude', ismember(si, args.exclude), ...
        'midlines', {m});
end
% A cell keeps the seedlings a JSON list even when there is one
job = struct('params', params, 'pix_per_mm', pix_per_mm, 'seedlings', {sdls});

jfin = fullfile(tdir, 'job.json');
rfin = fullfile(tdir, 'result.json');
fid  = fopen(jfin, 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(job));
fclose(fid);

cmd = sprintf('"%s" bending "%s" "%s"', exe, jfin, rfin);
% MATLAB points programs it starts at its own libraries; clear that
if ~ispc; cmd = ['env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH ' , cmd]; end
if ispc; cmd = ['"' , cmd , '"']; end % cmd.exe strips one pair of quotes
[st , out] = system(cmd);
if st ~= 0 || ~isfile(rfin)
    if contains(out, 'unknown command')
        error('hqBendingRust:outdated', ['The Rust tool has no bending yet: ' ...
            'it is older than HypoQuantyl.\nOpen build_rust.m and press Run, ' ...
            'then start again.']);
    end
    error('hqBendingRust:run', 'The Rust bending tool stopped with an error:\n%s', out);
end

R = jsondecode(fileread(rfin));

% ------------------------------- Results ------------------------------------ %
B             = struct;
B.params      = R.params;
B.hours       = (0 : nfrm - 1) * args.frm_per_hr;
B.distance_mm = vec(R.distance_mm, args.points)';
B.averaged    = vec(R.averaged, 0);
S             = R.seedlings;
if iscell(S); S = [S{:}]; end

B.tip_angle          = [];
B.tip_angle_relative = [];
if args.tip_angle
    B.tip_angle          = series(R.tip_angle, S, 'tip_angle', nfrm);
    B.tip_angle_relative = series(R.tip_angle_relative, S, ...
        'tip_angle_relative', nfrm);
end

B.curvature = [];
if args.curvature && isstruct(R.curvature)
    per = cell(1, numel(S));
    for si = 1 : numel(S)
        per{si} = mat(S(si).curvature);
    end
    B.curvature = struct('mean', mat(R.curvature), 'sem', mat(R.curvature_sem), ...
        'n', mat(R.curvature_n), 'per_seedling', {per});
end
end

function sr = series(T, S, fld, nfrm)
%% series: mean, sem, n over the seedlings and each seedling, per frame
sr = struct('mean', NaN(1, nfrm), 'sem', NaN(1, nfrm), 'n', zeros(1, nfrm), ...
    'per_seedling', NaN(numel(S), nfrm));
if isstruct(T)
    sr.mean = vec(T.mean, nfrm);
    sr.sem  = vec(T.sem, nfrm);
    sr.n    = vec(T.n, nfrm);
end
for si = 1 : numel(S)
    sr.per_seedling(si,:) = vec(S(si).(fld), nfrm);
end
end

function v = vec(x, n)
%% vec: a JSON number list as a row [null: NaN, also when all are null]
if iscell(x)
    x = cellfun(@(c) ifempty(c), x);
end
if isempty(x)
    v = NaN(1, n);
else
    v = double(x(:))';
end
end

function y = ifempty(c)
if isempty(c); y = NaN; else; y = double(c); end
end

function M = mat(m)
%% mat: {rows, cols, data column by column} as a matrix
if ~isstruct(m)
    M = [];
    return;
end
M = reshape(vec(m.data, m.rows * m.cols), m.rows, m.cols);
end

function args = parseInputs(varargin)
%% Parse input parameters
p = inputParser;
p.addParameter('tip_angle', 1);
p.addParameter('curvature', 1);
p.addParameter('skip_mm', 0.5);
p.addParameter('length_mm', 0.5);
p.addParameter('positive', 'right');
p.addParameter('smooth_mm', 0.1);
p.addParameter('smooth_frames', 1);
p.addParameter('points', 200);
p.addParameter('exclude', []);
p.addParameter('frm_per_hr', 0.08333);
p.addParameter('names', {});
p.parse(varargin{:});
args = p.Results;
end
