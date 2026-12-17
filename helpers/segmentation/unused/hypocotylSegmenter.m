function GSEGS = hypocotylSegmenter(gens, edate, vrb, path2subs, keepBoth, Nb, Nz, pz, Nd, pdp, pdx, pdy, pdw, pm, bpredict, zpredict, cpredict, sopt, mline, mscore, msample, myShps, zoomLvl, mpts, mmth, mparams, stolf, stolx, toFix, bwid, nopts, dsz, smth, npts, slens, mbuf, abuf, scl, href, par, flp, isdl, ihyp, rustseg)
%% hypocotylSegmenter: segmentation pipeline on a full dataset
% This is a wrapper script for the full segmentation pipeline
%
% Usage:
%   GSEGS = hypocotylSegmenter(gens, edate, vrb, path2subs, keepBoth, ...
%     Nb, Nz, pz, Nd, pdp, pdx, pdy, pdw, pm, ...
%     bpredict, zpredict, cpredict, sopt, mline, mscore, msample, myShps, ...
%     zoomLvl, mpts, mmth, mparams, stolf, stolx, toFix, bwid, nopts, ...
%     dsz, smth, npts, slens, mbuf, abuf, scl, href, par, flp, isdl, ihyp, ...
%     rustseg);
%
% Input:
%   rustseg: segment with the Rust tool [1] instead of MATLAB [0, default].
%            Needs the model export from export_for_rust.m and nopts = 0.
%
%
% Output:
%
%

%%
if nargin < 44; rustseg = 0; end
ngens = numel(gens);
GSEGS = cell(ngens, 1);

% Options shared by every frame. These include the neural net models, so they
% are packed once here instead of being copied on every call.
sargs = {'edate', edate, ...
    'Nb', Nb, 'Nz', Nz, 'pz', pz, 'Nd', Nd, 'pdp', pdp, ...
    'pdx', pdx, 'pdy', pdy, 'pdw', pdw, 'pm', pm, ...
    'bpredict', bpredict, 'zpredict', zpredict, ...
    'cpredict', cpredict, 'sopt', sopt, 'mline', mline, ...
    'mscore', mscore, 'msample', msample, 'myShps', myShps, ...
    'zoomLvl', zoomLvl, 'mpts', mpts, 'mmth', mmth, ...
    'mparams', mparams, 'tolfun', stolf, 'tolx', stolx, ...
    'toFix', toFix, 'bwid', bwid, 'nopts', nopts, 'dsz', dsz, ...
    'smth', smth, 'npts', npts, 'seg_lengths', slens, ...
    'mbuf', mbuf, 'scl', scl, 'href', href, 'par', 0, ...
    'vis', 0, 'fidx', 0, 'sav', 0, 'toFlip', flp, 'keepBoth', keepBoth, ...
    'path2subs', path2subs};

if par
    % Reuse the pool if one is already open (HypoQuantyl starts it once)
    if isempty(gcp('nocreate')); setupParpool(hqWorkerCount, 0); end

    % Send the models to each worker once for the whole run, rather than
    % re-sending them to every worker for every seedling
    SARGS = parallel.pool.Constant(sargs);
end
te = tic;
fprintf(['\n\n\n%s\n%s\n%s\n\n\nSEGMENTING %02d GENOTYPES' ...
    '\n\n\n%s\n%s\n%s\n\n\n'], sprA, sprA, sprA, ngens, sprA, sprA, sprA);
for gi = 1 : ngens
    % For each genotype
    gidx  = gi;
    gen   = gens(gidx);
    sdls  = gen.getSeedling;
    gttl  = gen.GenotypeName;
    mhyps = max(arrayfun(@(x) x.Lifetime, sdls));
    sidxs = arrayfun(@(x) x.getSeedlingIndex, sdls);
    nsdls = numel(sdls);

    tg = tic;
    fprintf('\n%s\nSEGMENTING GENOTYPE %02d of %02d [%s]\n%s\n', ...
        sprA, gi, ngens, gttl, sprA);

    % ------------------------------------------------------------------------ %
    % For each seedling
    fsdl  = nsdls;
    HSEG  = cell(mhyps,nsdls);
    asdls = isdl : fsdl;

    fprintf('\n\n%s\n%s\n\n\n%s | %d Frames | %d Seedlings\n\n\n%s\n%s', ...
        sprB, sprB, gttl, gen.TotalImages, fsdl, sprB, sprB);
    % ------------------------------------------------------------------------ %
    % Crop upper images and lower masks for all seedlings, frame by frame.
    % Seedlings share the same image files, so going frame by frame lets each
    % frame be read and thresholded once (Genotype caches it) instead of once
    % per seedling.
    hyps   = arrayfun(@(x) x.MyHypocotyl, sdls, 'UniformOutput', 0);
    nhyps  = cellfun(@(x) x.Lifetime, hyps);
    UIMGS  = cell(mhyps, nsdls);
    LMSKS  = cell(mhyps, nsdls);
    tc     = tic;
    fprintf('\n\n%s | Cropping %d Frames for %d Seedlings\n', ...
        gttl, mhyps, numel(asdls));
    for hidx = ihyp : mhyps
        for ns = asdls
            if hidx > nhyps(ns); continue; end
            sidx = sidxs(ns);
            h    = hyps{ns};

            % ---------------------- Upper Region ---------------------------- %
            if vrb; fprintf('\nUpper Hypocotyl '); end
            try
                UIMGS{hidx,ns} = h.getImage( ...
                    hidx, 'gray', 'upper', [], mbuf, abuf, scl);

                if vrb
                    fprintf(['| %s | gidx %02d | sidx %02d | hidx %02d | ' ...
                        '[good] |\n'], gttl, gidx, sidx, hidx);
                end
            catch
                fprintf(2, ['| %s | %s | gidx %02d | sidx %02d | hidx %02d | ' ...
                    '[No upper image] |\n'], mfilename, gttl, gidx, sidx, hidx);
                UIMGS{hidx,ns} = [];
            end

            % ---------------------- Lower Region ---------------------------- %
            if vrb; fprintf('Lower Hypocotyl '); end
            try
                LMSKS{hidx,ns} = h.getImage( ...
                    hidx, 'bw', 'lower', [], mbuf, abuf, scl);

                if vrb
                    fprintf(['| %s | gidx %02d | sidx %02d | hidx %02d | ' ...
                        '[good] |\n'], gttl, gidx, sidx, hidx);
                end
            catch
                fprintf(2, ['| %s | %s | gidx %02d | sidx %02d | hidx %02d | ' ...
                    '[No lower mask] |\n'], mfilename, gttl, gidx, sidx, hidx);
                LMSKS{hidx,ns} = [];
            end
        end
    end
    fprintf('\n%s | Cropped all frames [%.03f sec]\n', gttl, toc(tc));

    % ------------------------------------------------------------------------ %
    % Or segment every frame of this genotype in one call to the Rust tool
    if rustseg
        tr = tic;
        [ru , rl , rf] = deal({});
        for ns = asdls
            for hidx = ihyp : nhyps(ns)
                ru{end+1,1} = UIMGS{hidx,ns}; %#ok<AGROW>
                rl{end+1,1} = LMSKS{hidx,ns}; %#ok<AGROW>
                rf{end+1,1} = struct('GenotypeName', gttl, 'GenotypeIndex', gidx, ...
                    'SeedlingIndex', sidxs(ns), 'Frame', hidx, 'ns', ns); %#ok<AGROW>
            end
        end
        rf   = cell2mat(rf);
        hseg = hqSegmentRust(ru, rl, rmfield(rf, 'ns'), 'toFlip', flp, ...
            'keepBoth', keepBoth, 'nopts', nopts, 'dsz', dsz, 'smth', smth, ...
            'npts', npts);
        for i = 1 : numel(hseg)
            HSEG{rf(i).Frame, rf(i).ns} = hseg{i};
        end
        clear ru rl;
        GSEGS{gidx} = HSEG;
        fprintf('\n%s\nFINISHED %s GENOTYPE %02d of %02d with Rust [%.03f sec]\n%s\n', ...
            sprA, gttl, gidx, ngens, toc(tr), sprA);
        continue;
    end

    % ------------------------------------------------------------------------ %
    % Segment each seedling
    for ns = asdls
        sidx  = sidxs(ns);

        % -------------------------------------------------------------------- %
        % For each frame
        fhyp  = nhyps(ns);
        ahyps = ihyp : fhyp;

        ts = tic;
        fprintf('\n\n%s | Seedling %d of %d | %d Frames\n', ...
            gttl, sidx, fsdl, fhyp);

        % This seedling's upper images and lower masks, in frame order
        uimgs = UIMGS(ahyps, ns);
        lmsks = LMSKS(ahyps, ns);

        % ---------------------- Parallel Segmentation ----------------------- %
        if par
            fprintf('%s\n\t\t\t\t\tSegmenting on parallel threads\n%s\n', ...
                sprB, sprB);
            hseg = cell(numel(ahyps), 1);
            parfor hi = 1 : numel(ahyps)
                hidx = ahyps(hi);
                th   = tic;

                hseg{hi} = segmentFullHypocotyl(uimgs{hi}, lmsks{hi}, ...
                    SARGS.Value{:}, 'Frame', hidx, 'GenotypeName', gttl, ...
                    'GenotypeIndex', gidx, 'SeedlingIndex', sidx);

                fprintf(['FINISHED FRAME %d of %d ' ...
                    '[Seedling %d of %d] (%s) [%.03f sec]\n'], ...
                    hidx, fhyp, sidx, nsdls, gttl, mytoc(th, 'sec'));
            end
            HSEG(ahyps,ns) = hseg;
        else
            % ------------------ Single-Thread Segmentation ------------------ %
            fprintf('%s\n\t\t\t\t\tSegmenting on single-thread\n%s\n', ...
                sprB, sprB);
            for hi = 1 : numel(ahyps)
                hidx = ahyps(hi);
                th   = tic;

                HSEG{hidx,ns} = segmentFullHypocotyl(uimgs{hi}, lmsks{hi}, ...
                    sargs{:}, 'Frame', hidx, 'GenotypeName', gttl, ...
                    'GenotypeIndex', gidx, 'SeedlingIndex', sidx);

                fprintf(['FINISHED FRAME %d of %d ' ...
                    '[Seedling %d of %d] (%s) [%.03f sec]\n'], ...
                    hidx, fhyp, sidx, nsdls, gttl, mytoc(th, 'sec'));
            end
        end

        % Free this seedling's crops once segmented
        clear uimgs lmsks;
        UIMGS(:,ns) = {[]};
        LMSKS(:,ns) = {[]};

        fprintf(['\n\nFINISHED SEEDLING %d of %d (%s) | ' ...
            '%d Frames [%.03f sec]\n\n%s'], ...
            sidx, fsdl, gttl, fhyp, mytoc(ts, 'min'), sprB);
    end

    GSEGS{gidx} = HSEG;
    fprintf('\n%s\nFINSIHED %s GENOTYPE %02d of %02d [%.03f sec]\n%s\n', ...
        sprA, gttl, gidx, ngens, mytoc(tg, 'hrs'), sprA);
end

if par && ~rustseg; clear SARGS; end

GSEGS = cellfun(@(x) cell2mat(x), GSEGS, 'UniformOutput', 0);

fprintf(['\n\n\n%s\n%s\n%s\n\n\nFINISHED ALL %02d GENOTYPES [%.02f hrs]' ...
    '\n\n\n%s\n%s\n%s\n\n\n'], ...
    sprA, sprA, sprA, ngens, mytoc(te, 'hrs'), sprA, sprA, sprA);

end
