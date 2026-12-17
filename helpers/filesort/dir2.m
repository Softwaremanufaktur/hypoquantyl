function list = dir2(varargin)
%% dir2: same as 'dir', but without '.', '..' and hidden files
% Hidden files [names starting with a dot] include the .DS_Store files that
% macOS Finder puts in every folder it shows, and the ._ files macOS writes
% on external drives.
%
% Taken from Bill Cheatham's answer from Stack Overflow:
% https://stackoverflow.com/questions/21781046/matlab-list-files-excluding-directories-in-a-folder
%

list = dir(varargin{:});
list(startsWith({list.name}, '.')) = [];
end
