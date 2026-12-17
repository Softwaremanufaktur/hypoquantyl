function d = firstFolder(pth)
%% firstFolder: first subfolder of a folder [files and hidden entries skipped]
%
% Usage:
%   d = firstFolder(pth)
%
% Input:
%   pth: folder to look in
%
% Output:
%   d: dir entry of the first subfolder [with fields name and folder]
%

d = dir2(pth);
d = d([d.isdir]);
if isempty(d)
    error('firstFolder:none', ['No folder found in:\n%s\n\nCheck path_to_data ' ...
        'and tset in hypoquantyl_parameters_script.m.'], pth);
end
d = d(1);
end
