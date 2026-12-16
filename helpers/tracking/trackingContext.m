function ctx = trackingContext(msrc, mtrg, dsk, dres)
%% trackingContext: set-up shared by every point tracked between two frames
% Builds the source and target midline curves and the disk patch grid once per
% frame pair, so domainFinder does not rebuild them for each point.
%
% Usage:
%   ctx = trackingContext(msrc, mtrg, dsk, dres)
%
% Input:
%   msrc: source midline
%   mtrg: target midline
%   dsk: size of disk domain [default 12]
%   dres: resolution of disk domain [default 130]
%
% Output:
%   ctx: structure for domainFinder's 'ctx' option

if nargin < 3; dsk  = 12;  end
if nargin < 4; dres = 130; end

[scls , doms , dszs] = setupParams('myShps', 1, ...
    'diskScale', [dsk , dsk], 'diskDomain', [dres , dres]);

ctx      = struct;
ctx.msrc = msrc;
ctx.mtrg = mtrg;
ctx.dsk  = dsk;
ctx.dres = dres;
ctx.scl  = scls{1};
ctx.rdom = doms{1};
ctx.dsz  = dszs{1};
ctx.ws   = fiberBundle1d(msrc);
ctx.wt   = fiberBundle1d(mtrg);
end
