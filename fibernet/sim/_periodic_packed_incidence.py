"""Internal matrix-free incidence for verified connected packed periodic supports."""
import numpy as np
from scipy.sparse.linalg import LinearOperator
from ._periodic_grid_tree import _STENCIL

class _PackedIncidence(LinearOperator):
    def __init__(self,ij,N,reference_grid=None):
        if type(ij) is not np.ndarray or ij.dtype.kind not in "iu" or ij.ndim!=2 or ij.shape[1]!=2 or N<=0:
            raise ValueError("invalid internal packed incidence")
        if ij.size and (np.min(ij)<0 or np.max(ij)>=N or np.any(ij[:,0]==ij[:,1])):
            raise ValueError("invalid packed endpoints")
        self.i=np.array(ij[:,0],dtype=np.int32,copy=True)
        self.j=np.array(ij[:,1],dtype=np.int32,copy=True)
        self.i.flags.writeable=self.j.flags.writeable=False
        self.N=int(N);self.reference_grid=None if reference_grid is None else (reference_grid[0],reference_grid[2],reference_grid[3],reference_grid[7])
        super().__init__(dtype=np.dtype(np.float64),shape=(len(ij),N))
    def _matvec(self,v):
        x=np.asarray(v).reshape(-1);return x[self.j]-x[self.i]
    def _matmat(self,v):
        return v[self.j]-v[self.i]
    def _rmatvec(self,v):
        x=np.asarray(v).reshape(-1)
        return np.bincount(self.j,weights=x,minlength=self.N)-np.bincount(self.i,weights=x,minlength=self.N)
    def _rmatmat(self,v):
        return np.column_stack([self._rmatvec(v[:,k]) for k in range(v.shape[1])])
    def weighted_diagonal(self,g):
        return np.bincount(self.i,weights=g,minlength=self.N)+np.bincount(self.j,weights=g,minlength=self.N)
    def reference_inverse(self,g):
        if self.reference_grid is None:return None
        n,order,labels,keep=self.reference_grid
        mean=np.bincount(labels,g,minlength=9)[keep]/self.N
        blocks=mean[:,None,None]*np.array([[1.,-1.],[-1.,1.]])
        from ._periodic_reference_fft import reference_fft
        try:return reference_fft((n,n,n),_STENCIL[keep],blocks,(0,),grid_index=order)
        except (ValueError,np.linalg.LinAlgError,MemoryError):return None
