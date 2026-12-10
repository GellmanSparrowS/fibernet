# FiberNet 4.90.2

In eligible `checked_gauss` impact simulations, FiberNet reuses the faster repulsive contact calculation while coated fibers are outside adhesive reach. The existing contact calculation still handles fibers within adhesive reach and cases the fast calculation cannot handle. The public API and contact model are unchanged.
