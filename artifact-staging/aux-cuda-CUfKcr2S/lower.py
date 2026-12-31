import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from auxinax.optim import _gpu
import jax_triton as jt
import sys
import functools
from auxinax.optim._dion_polar import dion_polar
from types import SimpleNamespace
import triton
print(jax.__version__,jt.__version__,triton.__version__,flush=True)
cap=int(sys.argv[1]) if len(sys.argv)>1 else 90
jt.triton_call = functools.partial(jt.triton_call, compute_capability=cap)
mesh=jax.make_mesh((4,),('batch',), axis_types=(jax.sharding.AxisType.Auto,))
def lower(fn,*args):
    j=jax.jit(fn).trace(*args)
    txt=j.lower(lowering_platforms=('cuda',)).as_text()
    n=txt.count("custom_call @triton_kernel_call_ffi")
    print(n, len(txt),flush=True)
    return n
for dtype in (jnp.float32,jnp.float16):
    for trans in (False,True):
        k=513
        n=1029 if trans else 267
        shape=(k,n) if trans else (n,k)
        a=jax.ShapeDtypeStruct((8,3,*shape),dtype)
        d=jax.ShapeDtypeStruct((8,3,n,n),dtype)
        def f(a,d):
            out=_gpu.symmetric_product(a,a,d,alpha=-0.3,beta=0.1,transpose=trans,precision="tf32x3")
            assert jax.typeof(a).mat==jax.typeof(out).mat
            return out
        g = jax.shard_map(jax.vmap(jax.vmap(f)),mesh=mesh,in_specs=(P('batch',None,None,None),)*2,out_specs=P('batch',None,None,None))
        assert lower(g,a,d)==1
        assert lower(jax.grad(lambda a:jnp.sum(f(a,d=jnp.eye(n,dtype=dtype))**2)),jax.ShapeDtypeStruct(shape,dtype))==1
    _gpu.available=lambda x,**kw:True
    assert lower(lambda a: dion_polar(a,1e-8,use_gram=True,kernels=True,dtype=dtype),jax.ShapeDtypeStruct((256,320),jnp.float32))==16
print('OK')