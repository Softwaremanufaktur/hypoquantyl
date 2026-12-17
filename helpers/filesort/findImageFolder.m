function [epth , gnames , gexts] = findImageFolder(root)
%% findImageFolder: find the frames under a folder, at any depth
%
% Usage:
%   [epth , gnames , gexts] = findImageFolder(root)
%
% Starting at root [path_to_data/tset], each level is checked in turn:
%   - the folder holds frames itself: it is the only genotype
%   - some of its folders hold frames: those are the genotypes
%   - else: go on into its first folder
% So frames can sit directly in root, or any number of folders below it
% [e.g. tset/condition/genotype/frames, as before].
%
% Frames are .tif, .tiff, .jpg, .jpeg or .png files [any letter case]. A
% folder that mixes types stops with an error, so that frames are never
% silently left out.
%
% Input:
%   root: folder to search
%
% Output:
%   epth: experiment folder [the folder that holds the genotype folders]
%   gnames: names of the genotype folders in epth
%   gexts: per genotype, the file extensions of its frames [as cellstr]

p = root;
for lvl = 1 : 20
    if ~isfolder(p)
        error('findImageFolder:none', ['Folder not found:\n%s\n\nCheck ' ...
            'path_to_data and tset in hypoquantyl_parameters_script.m.'], p);
    end

    % Frames right here: this folder is the genotype
    ext = frameExtensions(p);
    if ~isempty(ext)
        [epth , g] = fileparts(p);
        gnames     = {g};
        gexts      = {ext};
        return;
    end

    % Folders with frames: those are the genotypes
    subs   = subFolders(p);
    gexts  = cellfun(@(s) frameExtensions(fullfile(p, s)), subs, ...
        'UniformOutput', 0);
    hasimg = ~cellfun(@isempty, gexts);
    if any(hasimg)
        epth   = p;
        gnames = subs(hasimg);
        gexts  = gexts(hasimg);
        return;
    end

    % Neither: go one level down
    if isempty(subs)
        error('findImageFolder:none', ['No frames [.tif .tiff .jpg .jpeg ' ...
            '.png] found in or below:\n%s\n\nCheck path_to_data and tset in ' ...
            'hypoquantyl_parameters_script.m.'], root);
    end
    p = fullfile(p, subs{1});
end
error('findImageFolder:deep', 'No frames found within 20 folders below:\n%s', root);
end

function subs = subFolders(p)
%% Visible subfolders, sorted by name
d    = dir(p);
d    = d([d.isdir] & ~startsWith({d.name}, '.'));
subs = sort({d.name});
end

function ext = frameExtensions(p)
%% Extensions of the frames in a folder [as written], or {} if none
IMGEXT = {'.tif' , '.tiff' , '.jpg' , '.jpeg' , '.png'};
d      = dir(p);
d      = d(~[d.isdir] & ~startsWith({d.name}, '.'));
ext    = {};
if isempty(d); return; end

[~ , ~ , ex] = cellfun(@fileparts, {d.name}, 'UniformOutput', 0);
isimg        = ismember(lower(ex), IMGEXT);
if ~any(isimg); return; end

ext = unique(ex(isimg));

% .tif/.tiff and .jpg/.jpeg are one type each; anything else is a mix
kind = regexprep(lower(ext), {'\.tiff$' , '\.jpeg$'}, {'.tif' , '.jpg'});
if numel(unique(kind)) > 1
    error('findImageFolder:mixed', ['The folder\n%s\nholds frames of ' ...
        'different types [%s]. Keep one type per folder.'], ...
        p, strjoin(ext, ' '));
end
end
