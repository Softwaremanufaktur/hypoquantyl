function img = loadFrame(frm)
%% loadFrame: image of a frame given either as a file path or as image data
% Tracking passes frames as file paths so that each frame is read only when it
% is needed, instead of holding every frame in memory. Image data is passed
% through unchanged, so callers that already hold images keep working.
%
% Usage:
%   img = loadFrame(frm)
%
% Input:
%   frm: file path to an image, or the image itself
%
% Output:
%   img: image as double [same values as double(imread(frm)); colour
%        frames are turned gray as hqReadFrame does]

if ischar(frm) || isstring(frm)
    img = double(hqReadFrame(frm));
else
    img = frm;
end
end
