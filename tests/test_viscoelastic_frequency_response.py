"""Harmonic constitutive response, independent Decimal and history checks."""
from decimal import Decimal, localcontext
import math
import struct

import numpy as np
import pytest

from fibernet.core.viscoelastic import LinearViscoelasticMaterial as Material


def oracle(law, w):
    with localcontext() as ctx:
        ctx.prec = 90
        d = Decimal.from_float
        a = d(law.equilibrium_modulus)
        b = d(law.parallel_viscosity) * d(w)
        for e, t in law.branches:
            z = d(w) * d(t)
            q = 1 + z*z
            a += d(e)*z*z/q
            b += d(e)*z/q
        return complex(float(a), float(b))


def test_normal_families_and_zero_frequency():
    assert Material(3.).complex_modulus(5.) == 3.+0j
    assert Material.kelvin_voigt(3.,2.).complex_modulus(5.) == 3.+10j
    assert Material.maxwell(2.,4.).complex_modulus(.5) == 1.+1j
    assert callable(Material.complex_modulus)
    m = Material.standard_linear_solid(3.,2.,.1)
    assert m.complex_modulus(0.) == 3.+0j
    assert m.complex_modulus(10.) == 4.+1j


@pytest.mark.parametrize("e,t,eta", [
    (1e6,.2,0.), (1e300,1e100,0.), (1e250,1e-200,0.), (1e250,1e-200,1e-60),
    (1e-180,1e300,0.),
])
def test_scaled_response_matched_to_independent_decimal(e,t,eta):
    law=Material(1e-15,((e,t),),eta)
    for w in (0.,1e-250,1e-100,.2,5.,29.,1e100,1e250):
        try:
            got=law.complex_modulus(w)
        except FloatingPointError as exc:
            # Repository-wide native imports can enable flush-to-zero. It is
            # correct to refuse only when this modeled arithmetic underflows.
            if str(exc)!="subnormal frequency arithmetic requires gradual underflow":
                raise
            low=struct.unpack(">d",bytes.fromhex("0000000000000001"))[0]
            assert not (low>0 and low+low>0)
            continue
        want=oracle(law,w)
        for u,v in ((got.real,want.real),(got.imag,want.imag)):
            assert math.isclose(u,v,rel_tol=7e-15,abs_tol=5e-323)


def test_fail_closed_at_incompatible_subnormal_or_overflow(monkeypatch):
    from fibernet.core import viscoelastic as v
    with pytest.raises(FloatingPointError,match="exceeds binary64"):
        Material.kelvin_voigt(1.,1e307).complex_modulus(1e100)
    for w in (-1.,True,"2",float("inf"),float("nan")):
        with pytest.raises(ValueError,match="angular_frequency"):
            Material(2.).complex_modulus(w)
    monkeypatch.setattr(v,"_SMALLEST_SUBNORMAL",0.)
    with pytest.raises(FloatingPointError,match="gradual underflow"):
        Material(1.,((1e-180,1e-100),)).complex_modulus(1e-100)
    assert Material(1.).complex_modulus(3.)==1.+0j


def test_harmonic_material_trial_refines_to_complex_response():
    m=Material(1e6,((2e6,.2),(3e5,.06)),1.2e3)
    amplitude=1e-3
    w=11.
    period=2*math.pi/w
    target=m.complex_modulus(w)
    def run(samples):
        old=0.
        state=np.zeros(len(m.branches))
        sine,cosine,stress=[],[],[]
        for i in range(1,10*samples+1):
            phase=(i%samples)*(2*math.pi/samples)
            x=math.sin(phase)
            out=m.trial(amplitude*x,old,state,period/samples)
            old=amplitude*x
            state=out["viscous_strain"]
            if i>9*samples:
                sine.append(x)
                cosine.append(math.cos(phase))
                stress.append(out["stress"])
        return 2*complex(np.dot(stress,sine),np.dot(stress,cosine))/(samples*amplitude)
    coarse,fine=run(128),run(256)
    err=lambda z:abs(z-target)/abs(target)
    assert err(coarse)<.01 and err(fine)<.55*err(coarse)


def test_stored_subnormal_frequency_can_have_normal_modulus():
    frequency=struct.unpack(">d",bytes.fromhex("0000000000000001"))[0]
    law=Material(1.,((1e300,1e100),))
    if not (frequency>0. and frequency+frequency>0.):
        with pytest.raises(FloatingPointError,match="gradual underflow"):
            law.complex_modulus(frequency)
    else:
        q=law.complex_modulus(frequency)
        ref=oracle(law,frequency)
        assert q.real==ref.real
        assert q.imag>1e70
        assert math.isclose(q.imag,ref.imag,rel_tol=5e-15)


def test_multiple_individually_unrepresentable_losses_accumulate_first():
    tiny=struct.unpack(">d",bytes.fromhex("0000000000000001"))[0]
    law=Material(1.,((1e-300,2e-24),(1e-300,2e-24)))
    if not (tiny>0. and tiny+tiny>0.):
        with pytest.raises(FloatingPointError,match="gradual underflow"):
            law.complex_modulus(1.)
    else:
        assert law.complex_modulus(1.).imag==tiny!=0.
        assert law.complex_modulus(1.)==oracle(law,1.)
        with pytest.raises(FloatingPointError,match="up to 64 branches"):
            Material(1.,((1e-300,2e-24),)*65).complex_modulus(1.)
