function F = trackingWholeCurve(gimgs, gmids, npcts, varargin)
%% trackingWholeCurve: tracking all points through all frames
%
% Usage:
%   F = trackingWholeCurve(gimgs, gmids, npcts, varargin)
%
% Input:
%   gimgs:
%   gmids:
%   npcts: total points to track [default 61]
%   varargin: various options
%       ifrm: starting frame for tracking [default 1]
%       ffrm: ending frame for tracking [default []]
%       skp: frames to skip per tracking [default 1]
%       dsk: size of disk domain [default 12]
%       dres: resolution of disk domain [default 130]
%       symin: minimum stretch value [default 1.0]
%       symax: maximum stretch value [default 1.3]
%       itrs: max iterations for patternsearch [default 500]
%       tolf: termination tolerance function value [default 1e-8]
%       tolx: termination tolerance x-value [default 1e-8]
%       dlt: default distance (pix) to search from point [default 20]
%       eul: track using Lagrangian (0) or Eulerian (1) mode [default 1]
%
% Output:
%   F: tracked percentages and stretch values on target image

%% Parse inputs
args = parseInputs(varargin);
for fn = fieldnames(args)'
    feval(@() assignin('caller', cell2mat(fn), args.(cell2mat(fn))));
end

%
ipcts = 0 : 1 / (npcts - 1) : 1;
if isempty(ffrm); nfrms = numel(gimgs); else; nfrms = numel(ifrm : ffrm); end
ppcts = cell(1, npcts);

%
tf = tic;
F  = cell(nfrms, npcts);

if par && eul
    % Eulerian points do not depend on the previous frame, so each frame pair
    % runs as one job on one worker. Each pair's images go to one worker only,
    % and workers never wait on each other. Frames given as file paths are read
    % by the worker itself, so the client never holds them.
    F = trackPairsParallel(gimgs, gmids, nfrms, ipcts, ppcts, ...
        dsk, dres, dlt, symax, itrs, tolf, tolx);

    fprintf('Tracked %02d frames [%.02f min]\n%s\n', ...
        nfrms, mytoc(tf, 'min'), sprB);
    return;
end

itrg = [];
for frm1 = 1 : nfrms
    frm2 = frm1 + 1;

    % Frames may be file paths: read each one once, reusing this pair's target
    % as the next pair's source
    if frm1 == 1; isrc = loadFrame(gimgs{frm1}); else; isrc = itrg; end
    itrg = loadFrame(gimgs{frm2});
    msrc = gmids{frm1};
    mtrg = gmids{frm2};

    if par
        peul   = eul;
        pdsk   = dsk;
        pdres  = dres;
        pdlt   = dlt;
        psymax = symax;
        pitrs  = itrs;
        ptolf  = tolf;
        ptolx  = tolx;
        parfor pct = 1 : npcts
            % Initial percentages to evaluate first frame
            ipct = ipcts(pct);
            ppct = ppcts{pct};

            fprintf(['| Frame %d to %d of %02d | Point %02d of %02d | ' ...
                'eul %d | '], frm1, frm2, nfrms, pct, npcts, peul);
            F{frm1,pct} = trackMidline(isrc, itrg, msrc, mtrg, ...
                ipct, ppct, pdsk, pdres, pdlt, psymax, pitrs, ptolf, ptolx);
        end
    else
        % Midline curves and patch grid are shared by all points of this pair
        ctx = trackingContext(msrc, mtrg, dsk, dres);
        for pct = 1 : npcts
            % Initial percentages to evaluate first frame
            ipct = ipcts(pct);
            ppct = ppcts{pct};

            fprintf(['| Frame %d to %d of %02d | Point %02d of %02d | ' ...
                'eul %d | '], frm1, frm2, nfrms, pct, npcts, eul);
            F{frm1,pct} = trackMidline(isrc, itrg, msrc, mtrg, ...
                ipct, ppct, dsk, dres, dlt, symax, itrs, tolf, tolx, ctx);
        end
    end

    % Set positions to point if Eulerian
    if ~eul
        ipcts = getDim(cat(1, F{frm1,:}),1)';
        if frm1 > 1
            ppcts = getDim(cat(1, F{frm1-1,:}),1)';
            ppcts = arrayfun(@(x) x, ppcts, 'UniformOutput', 0);
        end
    end

    fprintf('%s\n', sprB);
end

fprintf('Tracked %02d frames [%.02f min]\n%s\n', ...
    nfrms, mytoc(tf, 'min'), sprB);
end

function F = trackPairsParallel(gimgs, gmids, nfrms, ipcts, ppcts, varargin)
%% trackPairsParallel: track frame pairs as separate jobs on the parallel pool
% At most 2 jobs per worker are queued at once. Queued jobs hold a copy of their
% inputs, so this keeps client memory bounded however many frames there are.
pool  = gcp;
nmax  = 2 * pool.NumWorkers;
npcts = numel(ipcts);
F     = cell(nfrms, npcts);
futs  = parallel.FevalFuture.empty(0, 1);
frms  = zeros(0, 1);
nxt   = 1;
ndone = 0;

try
    while ndone < nfrms
        % Keep the queue topped up
        while nxt <= nfrms && numel(futs) < nmax
            futs(end+1,1) = parfeval(pool, @trackFramePair, 1, ...
                gimgs{nxt}, gimgs{nxt+1}, gmids{nxt}, gmids{nxt+1}, ...
                ipcts, ppcts, varargin{:}); %#ok<AGROW>
            frms(end+1,1) = nxt; %#ok<AGROW>
            nxt           = nxt + 1;
        end

        % Collect whichever job finishes first, then drop its future
        [fi , fout] = fetchNext(futs);
        frm1        = frms(fi);
        F(frm1,:)   = fout;
        futs(fi)    = [];
        frms(fi)    = [];
        ndone       = ndone + 1;

        fprintf('| Frame %d to %d of %02d | %02d points | [%d of %d done]\n', ...
            frm1, frm1 + 1, nfrms, npcts, ndone, nfrms);
    end
catch err
    cancel(futs);
    rethrow(err);
end
end

function f = trackFramePair(isrc, itrg, msrc, mtrg, ipcts, ppcts, dsk, dres, dlt, symax, itrs, tolf, tolx)
%% trackFramePair: track every midline point from one frame to the next
% isrc, itrg: images, or file paths to read them from
isrc  = loadFrame(isrc);
itrg  = loadFrame(itrg);
npcts = numel(ipcts);
f     = cell(1, npcts);
ctx   = trackingContext(msrc, mtrg, dsk, dres);
for pct = 1 : npcts
    f{pct} = trackMidline(isrc, itrg, msrc, mtrg, ipcts(pct), ppcts{pct}, ...
        dsk, dres, dlt, symax, itrs, tolf, tolx, ctx);
end
end

function args = parseInputs(varargin)
%% Parse input parameters for Constructor method
% Required
p = inputParser;

% Main Parameters
p.addOptional('ifrm', 1);
p.addOptional('ffrm', []);
p.addOptional('skp', 1);
p.addOptional('dsk', 12);    % Size of disk domain
p.addOptional('dres', 130);  % Resolution for disk domain
p.addOptional('symin', 1.0); % Min stretch value
p.addOptional('symax', 1.3); % Max stretch value
p.addOptional('itrs', 500);  % Maximum iterations
p.addOptional('tolf', 1e-8); % Termination tolerance for function value
p.addOptional('tolx', 1e-8); % Termination tolerance for x-value
p.addOptional('dlt', 20);    % Default distance to set lower bound above point
p.addOptional('eul', 1);     % Eulerian (1) or Lagrangian (0)
p.addOptional('par', 0);     % Run in parallel

% Parse arguments and output into structure
p.parse(varargin{1}{:});
args = p.Results;
end