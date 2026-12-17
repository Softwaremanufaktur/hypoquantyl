function img = hqReadFrame(fin)
%% hqReadFrame: read a frame as a grayscale image
%
% Usage:
%   img = hqReadFrame(fin)
%
% Like imread, but colour frames [e.g. JPGs from a camera or Lightroom]
% come back as grayscale with rgb2gray, and an alpha channel is dropped.
% Gray frames are returned unchanged, in their own type [uint8, uint16].
%
% Input:
%   fin: path to the frame
%
% Output:
%   img: grayscale image

img = imread(fin);
if size(img, 3) == 2; img = img(:,:,1); end % gray + alpha
if size(img, 3) >= 3
    img = rgb2gray(img(:,:,1:3));
end
end
