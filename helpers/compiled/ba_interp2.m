function Z = ba_interp2(F, X, Y, method)
% Fast nearest, bi-linear and bi-cubic interpolation for image data
%
% Usage:
% ------
%     Z = ba_interp2(F, X, Y, [method])
%
% where method is one off nearest, linear, or cubic.
%
% F    is a WxHxD Image with an arbitray number of layers D.
% X, Y are I_1 x ... x I_n matrices with the x and y coordinates to
%      interpolate.
% Z    is a I_1 x ... x I_n x D matrix, which contains the interpolated image channels.
%
% Notes:
% ------
% This method handles the border by repeating the closest values to the point accessed.
% This is different from matlabs border handling.
%
% Example
% ------
%
%    %% The mandrills eye
%    clear
%    IMG=load('mandrill');
%    IMG = ind2rgb(IMG.X, IMG.map);
%    [Dx Dy] = meshgrid(130:0.1:250, -150:0.1:-50);
%
%    R = [cos(pi/4) sin(pi/4); -sin(pi/4) cos(pi/4)];
%    RD = R * [Dx(:)'; Dy(:)'] + 250;
%    RDx = reshape(RD(1,:), size(Dx));
%    RDy = reshape(RD(2,:), size(Dy));
%
%    methods = {'nearest', 'linear', 'cubic'};
%    la=nan(1,3);
%    for i=1:3
%      la(i) = subplot(2,2,i);
%      tic;
%      IMG_R = ba_interp2(IMG, RDx, RDy, methods{i});
%      elapsed=toc;
%      imshow(IMG_R);
%      title(sprintf('Rotation and zoom using %s interpolation took %gs', methods{i}, elapsed));
%    end
%    linkaxes(la);
%
% Licence:
% --------
% GPL
% (c) 2008 Brian Amberg
% http://www.brian-amberg.de/
if nargin < 4; method = 'linear'; end

% Look for the compiled version once, instead of letting every call throw and
% catch an error when it is missing (this is called thousands of times a frame)
persistent hasMex
if isempty(hasMex)
    hasMex = exist('ba_interp2_c', 'file') == 3;
    if ~hasMex
        warning('ba_interp2:noMex', ['Compiled ba_interp2_c not found for ' ...
            'this platform: using interp2, which is much slower and handles ' ...
            'image borders differently. To build it, open compile_mex.m ' ...
            'in the HypoQuantyl folder and press Run.']);
    end
end

if hasMex
    try
        % Try compiled version
        Z = ba_interp2_c(F, X, Y, method);
    catch err
        if contains(lower(err.identifier), 'mex')
            % The file exists but cannot be loaded [on macOS often because
            % it was copied from another Mac and is quarantined]: stop
            % trying, and say so once
            hasMex = false;
            warning('ba_interp2:mexFailed', ['Compiled ba_interp2_c could ' ...
                'not be loaded, using the slower interp2 instead:\n%s\n' ...
                'On macOS, if the file was copied from another computer, ' ...
                'run in Terminal:\n  xattr -d com.apple.quarantine "%s"\n' ...
                'then restart MATLAB. Or build your own with compile_mex.m.'], ...
                err.message, which('ba_interp2_c'));
        end
        % Default to matlab's interp2
        Z = interp2(F, X, Y, method);
    end
else
    % Default to matlab's interp2
    Z = interp2(F, X, Y, method);
end
end