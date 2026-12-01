# dft.py
#
# =====================================================================
#  Semilocal and local hybrid exchange-correlation energy densities
#  (TensorFlow, per volume, spin resolved)
# =====================================================================
#
# Used by the NN-LMF training code and by evaluate_functional.py.
# All functions take per grid point arrays (atomic units) and return
# energy densities per volume, i.e. E = sum_g w_g e(r_g).
#
# Contents
#   make_exc_density_calc   builds the full local (double) hybrid e_xc
#   _xlda, _xpbe            LDA and PBE exchange (per spin channel)
#   _range_sep_dfa_hirao    short-range screening of semilocal exchange
#                           (range-separated variant, omega = 0.233)
#   _b95, _b97              B95 and B97 correlation (OS + SS)
#   _cpwlda                 Perdew-Wang LDA correlation
#   _qac_pade, _qac_erf     optional QAC functions (based on the
#   _mb86x, _xUxproynov     modified Becke-Roussel exchange hole)
#
# Spin conventions: ra, rb spin densities; gaa, gab, gbb the gradient
# invariants grad rho_s . grad rho_s'; ta, tb kinetic energy densities
# tau_s = 0.5 sum_i |grad phi_is|^2; la, lb Laplacians.
#
# Small floors on densities and denominators keep the TensorFlow
# graph free of Inf/NaN in low-density regions (and their gradients
# finite during training).

import math
from typing import Union

import tensorflow as tf



TfFloat = Union[float, tf.Tensor]
_DENS_FLOOR   = 1.0e-11          #  roughly one electron in 10⁶ Bohr³
_DENOM_FLOOR1 = 1.0e-18          #  protects ρ^(8/3)
_DENOM_FLOOR2 = 1.0e-24          #  protects ρ^(5/3) etc.
_EPS_ZETA  = 1.0e-8      # keeps |zeta| < 1
_EPS_THETA = 1.0e-12     # keeps t1, t4 ≥ 1e-12
def _rho_safe(r):
    """Lower-bound the density so we never divide by zero."""
    return tf.maximum(r, _DENS_FLOOR)

def _inv_r83(r):
    """Return 1 / r^(8/3) but saturate the denominator at 1e-20."""
    return 1.0 / tf.maximum(tf.pow(r, 8.0/3.0), _DENOM_FLOOR1)

def _inv_r53(r):
    """Return 1 / r^(5/3) with a similar safeguard."""
    return 1.0 / tf.maximum(tf.pow(r, 5.0/3.0), _DENOM_FLOOR2)

def _safe_div(num, denom, eps=1.0e-11):
    """Stable division that never yields Inf/NaN."""
    return num / tf.maximum(denom, eps)

# -----------------------------------------------------------------------------
# XC builder factory (unchanged interface)
# -----------------------------------------------------------------------------

def make_exc_density_calc(
    x_model: str,
    c_model: str,
    rs_model: bool,
    scal_opp: TfFloat,
    scal_ss: TfFloat,
    c_ss: TfFloat,
    c_opp: TfFloat,
    nlx: float,
    qac,
) -> tf.types.experimental.GenericFunction:  # pragma: no cover – TF specific
    """Return a tf.function that computes e_xc per grid point.

    x_model   'PBE' (only option); nlx scales PBE vs LDA exchange
              (nlx = 1: pure PBE exchange)
    c_model   'B97' or 'B95' semilocal correlation
    rs_model  True: range-separated variant (semilocal exchange screened,
              short-range exact exchange easr/ebsr from the features)
    scal_opp, scal_ss, c_ss, c_opp   correlation parameters (may be
              trainable tf.Variables)
    qac       ('none',) or ('Pade', p1, p2, d) or ('Erf', a, b); with
              'none' the QAC factor is 0.5, so 2 * qac = 1

    Without QAC and range separation the returned function evaluates
        e_xc = e_x^HF + (1 - LMF_x) (e_x^DFA - e_x^HF)
             + (1 - LMF_MP2) e_c^DFA + LMF_MP2 e_c^MP2
    i.e. local mixing of exact/semilocal exchange and of MP2/semilocal
    correlation.
    """

    @tf.function
    def exc_density_calc(
        LMF_x: tf.Tensor,      # (batch, 1)
        LMF_MP2: tf.Tensor,    # (batch, 1)
        features: tf.Tensor,   # (batch, 15)
    ) -> tf.Tensor:

       # LMF_x = tf.squeeze(LMF_x_, axis=1)
       # LMF_MP2 = tf.squeeze(LMF_MP2_, axis=1)

        """Pointwise e_xc – returns shape (batch, 1)."""
        # unpack feature tensor ------------------------------------------------
        # column layout of features (15 columns):
        #   0 ra   1 rb   2 gaa   3 gab   4 gbb   5 exx_a   6 exx_b
        #   7 ta   8 tb   9 la   10 lb   11 easr   12 ebsr
        #   13 mp2_opp   14 mp2_par
        ra, rb = features[:, 0], features[:, 1]
        gaa, gab, gbb = features[:, 2], features[:, 3], features[:, 4]       # |∇ρ|²
        exx_a, exx_b = features[:, 5], features[:, 6]
        ta, tb =  features[:, 7],  features[:, 8]
        la, lb =    features[:, 9],  features[:, 10]
        easr, ebsr = features[:, 11],  features[:, 12]
        mp2_opp, mp2_par = features[:, 13], features[:, 14]

        # Exchange ---------------------------------------------------------
        if x_model == "PBE":
            ex_dfa_a = _xpbe(ra, gaa) * nlx + _xlda(ra) * (1.0 - nlx)
            ex_dfa_b = _xpbe(rb, gbb) * nlx + _xlda(rb) * (1.0 - nlx)
            if rs_model:
                omega = 0.233
                ex_dfa_a = _range_sep_dfa_hirao(ra, ex_dfa_a, omega)
                ex_dfa_b = _range_sep_dfa_hirao(rb, ex_dfa_b, omega)
            ex_dfa = ex_dfa_a + ex_dfa_b
        else:
            raise ValueError("Only 'PBE' exchange supported")
        # exact exchange per volume (same convention as E_x(HF) =
        # 0.5 int (exx_a + exx_b) in the orbital generation)
        esr_total = 0.5 * (easr + ebsr)
        exx_total = 0.5 * (exx_a + exx_b)


        scal_opp_tensor = tf.identity(scal_opp)
        scal_ss_tensor  = tf.identity(scal_ss)
        c_ss_tensor     = tf.identity(c_ss)
        c_opp_tensor    = tf.identity(c_opp)

        if c_model == 'B95':
            ec_dfa = _b95(
                scal_opp_tensor, scal_ss_tensor,
                c_ss_tensor, c_opp_tensor,
                ra, gaa, rb, gbb, ta, tb


         )
        elif c_model == 'B97':
            ec_dfa = _b97(
                scal_opp_tensor, scal_ss_tensor,
                c_ss_tensor, c_opp_tensor,
                ra, gaa, rb, gbb, ta, tb
            )
        else:
            raise ValueError("Only 'B95' or 'B97' correlation is supported in this version.")

        # QAC factor (0.5 without QAC, so that 2 * qac_res = 1 below)
        if (qac[0] == 'Pade'):
            qac_res, fsr = _qac_pade(0.878795,17.388, qac[1],qac[2],qac[3],ra,rb,gaa,gbb,ta,tb,la,lb,exx_a,exx_b)
        elif (qac[0] == 'Erf'):
            qac_res, fsr = _qac_erf(0.878795, 17.388, qac[1] ,qac[2] ,ra,rb,gaa,gbb,ta,tb,la,lb,exx_a,exx_b)
        else:
            qac_res, fsr = 0.5, 0.0


        # local mixing: exact exchange plus the semilocal correction
        # weighted by (1 - LMF_x), and semilocal / MP2 correlation mixed
        # by LMF_MP2 (MP2 used as the OS + SS sum)
        if rs_model:
            e_xc = (
                 exx_total + (2 * qac_res * (1.0 - LMF_x) * (ex_dfa - esr_total)
            + (1.0 - LMF_MP2) * ec_dfa
            + LMF_MP2 * (mp2_opp + mp2_par)
            ))
        else:
            e_xc = (
                 exx_total +  (2 * qac_res *  (1.0 - LMF_x) * (ex_dfa - exx_total)
            + (1.0 - LMF_MP2) * ec_dfa
            + LMF_MP2 * (mp2_opp + mp2_par)
            ))


        # Variant with a constant exact exchange admixture of 0.6
        # (global hybrid exchange instead of LMF_x), kept for reference:
        #if rs_model:
        #    e_xc = (
        #         exx_total + (2 * qac_res * (1.0 - 0.6) * (ex_dfa - esr_total)
       #     + (1.0 - LMF_MP2) 
         #       + ec_dfa
        #    + LMF_MP2 * (mp2_opp + mp2_par)
            #))
       # else:
        #    e_xc = (
         #        exx_total +  (2 * qac_res *  (1.0 - 0.6) * (ex_dfa - exx_total)
            #+ (1.0 - LMF_MP2) 
          #  + ec_dfa
            #+ LMF_MP2 * (mp2_opp + mp2_par)
           # ))
        return tf.expand_dims(e_xc, axis=1)

    return exc_density_calc

# -----------------------------------------------------------------------------
# QAC (not used by the trained DLDH models, which use qac = ('none',))
#   Switching function of z = e_x^mBR / e_x^HF - 1, computed from the
#   modified Becke-Roussel (mBR86) exchange hole model; returns the QAC
#   factor X in [0.5, ...] and an auxiliary switching value.
# -----------------------------------------------------------------------------
@tf.function
def _qac_pade(lamb,bet,p1,p2,d,ra,rb,gaa,gbb,ta,tb,la,lb,exx_a,exx_b):
    """Pade-type QAC factor X = 0.5 + d/2 * a z^b / (1 + a z^b)."""
    r_a   = tf.math.maximum(ra,1.0E-12)
    r_b   = tf.math.maximum(rb,1.0E-12)
    g_aa  = tf.math.maximum(gaa,1.0E-24)
    g_bb  = tf.math.maximum(gbb,1.0E-24)
    l_a   = tf.math.sign(la)* tf.math.maximum(tf.math.abs(la),1.0E-24) #16
    l_b   = tf.math.sign(lb)* tf.math.maximum(tf.math.abs(lb),1.0E-24)
    t_a   = tf.math.maximum(ta,1.0E-16)
    t_b   = tf.math.maximum(tb,1.0E-16)
    ex_dfa_a = _mb86x(lamb,bet,r_a,g_aa,t_a,l_a)
    ex_dfa_b = _mb86x(lamb,bet,r_b,g_bb,t_b,l_b)

    z=tf.math.maximum((ex_dfa_a+ex_dfa_b)/(exx_a+exx_b-1.0E-9)-1.0,0.0)
    bb   = (-4.0 * math.log(3.0)/math.log(p1/p2))
    aa   = 9.0 *p2**(-bb)
    tmp  = aa*z**bb/(1.0+aa*z**bb)
    X    = 0.5 + d*tmp/2.0
    return X, tmp
@tf.function
def _qac_erf(lamb,bet,a,b,ra,rb,gaa,gbb,ta,tb,la,lb,exx_a,exx_b):
    """Error function QAC factor X = 0.5 + erf(b z) / 2, z switched on above a."""
    r_a  = tf.math.maximum(ra,1.0E-12)
    r_b   = tf.math.maximum(rb,1.0E-12)
    g_aa  = tf.math.maximum(gaa,1.0E-24)
    g_bb  = tf.math.maximum(gbb,1.0E-24)
    l_a   = tf.math.sign(la)* tf.math.maximum(tf.math.abs(la),1.0E-24) #16
    l_b   = tf.math.sign(lb)* tf.math.maximum(tf.math.abs(lb),1.0E-24)
    t_a   = tf.math.maximum(ta,1.0E-16)
    t_b   = tf.math.maximum(tb,1.0E-16)
    ex_dfa_a = _mb86x(lamb,bet,r_a,g_aa,t_a,l_a)
    ex_dfa_b = _mb86x(lamb,bet,r_b,g_bb,t_b,l_b)

    zorg=tf.math.maximum((ex_dfa_a+ex_dfa_b)/(exx_a+exx_b-1.0E-9)-1.0,0.0)
    erfz = tf.math.erf(12.0 * (zorg-a))
    z    = zorg * tf.math.maximum(erfz, 0.0)
    z    = tf.math.maximum(z,1.0e-8)
    bz   = b * z
    X    = 0.5 + tf.math.erf(b*z)/2.0
    X2   = tf.math.maximum(tf.math.erf(12.0 * (zorg-a)), 0.0)
    return X, X2

@tf.function
def _mb86x(lamb,bet,rho,gamma,tau,lapl):
    """Modified Becke-Roussel (mBR86) exchange energy density of one spin
    channel, with parameters lamb (lambda) and bet (beta)."""

    k_f= (6.0   * math.pi ** 2 * rho) ** (1.0/3.0)
    xx = tf.math.sqrt(gamma)/rho ** (4.0 / 3.0)
    ff = (1.0 + 10.0 * (70.0 / 27.0) / (4.0 * (6.0 * math.pi ** 2)
           ** (2.0/3.0)) * (2.0 * lamb - 1.0) ** 2 * xx ** 2 + bet /
          (16.0 * (6.0 * math.pi ** 2)** (4.0 / 3.0)) * (2.0 * lamb -
          1.0) ** 4 * xx ** 4)**(1.0/10.0)

    d = 2.0 * tau - 0.25 * (2.0 * lamb - 1.0)**2 * gamma/rho
    q = (1.0/6.0) * (2.0 * (lamb ** 2 - lamb + 0.5) * lapl + 6.0/5.0
                     * k_f ** 2 * rho * (ff ** 2 - 1.0) -2.0 * d)
    q= tf.math.sign(q) * tf.math.maximum(tf.math.abs(q),1.0E-60)
    y_br = (2.0/3.0) * math.pi ** (2.0/3.0) * rho ** (5.0/3.0)/q
    x_br = _xUxproynov(y_br)
    x_br=tf.math.maximum(x_br,1.0E-12) #12

    e_br = (-0.5 * rho/(x_br ** 3.0 * tf.math.exp(-x_br)/(8.0 * math.pi
                                                          * rho))
            ** 0.33333333 * (1.0 - tf.math.exp(-x_br) * (1.0 + 0.5 * x_br)))
    return e_br

@tf.function
def _xUxproynov(y):
    """Solve x exp(-2x/3) / (x - 2) = y for x (Becke-Roussel hole
    parameter): rational initial guess (Proynov) and Newton steps."""
    #part of mBR86
    A1 = 1.5255251812009530
    A3 = 0.4292036732051034
    C0 = 0.7566445420735584
    C1 =-2.6363977871370960
    C2 = 5.4745159964232880
    C3 =-12.657308127108290
    C4 = 4.1250584725121360
    C5 =-30.425133957163840
    D0 = 0.00004435009886795587
    D1 = 0.58128653604457910
    D2 = 66.742764515940610
    D3 = 434.26780897229770
    D4 = 824.77657660522390
    D5 = 1657.9652731582120
    B = 2.085749716493756
    A2 = 0.4576575543602858
    B0 = 0.4771976183772063
    B1 =-1.7799813494556270
    B2 = 3.8433841862302150
    B3 =-9.5912050880518490
    B4 = 2.1730180285916720
    B5 =-30.425133851603660
    E0 = 0.00003347285060926091
    E1 = 0.47917931023971350
    E2 = 62.392268338574240
    E3 = 463.14816427938120
    E4 = 785.23603501040290
    E5 = 1657.9629682232730

    g  = -tf.math.atan(A1 * y + A2) + A3
    p1 = C0 + C1 * y + C2 * y * y + C3 * y ** 3 + C4 * y ** 4 + C5 * y ** 5
    p2 = B0 + B1 * y + B2 * y * y + B3 * y ** 3 + B4 * y ** 4 + B5 * y ** 5
    xx_l0  = g * p1/p2

    g1 = tf.math.log(1.0/(B * (tf.math.abs(y)+1.0E-8)) + tf.math.sqrt(1.0/(B * tf.math.abs(y)+1.0E-8)) ** 2 + 1.0) +2.0
    p1 = D0 + D1 * y + D2 * y * y + D3 * y ** 3 + D4 * y ** 4 + D5 * y ** 5
    p2 = E0 + E1 * y + E2 * y * y + E3 * y ** 3 + E4 * y ** 4 + E5 * y ** 5
    xx_else  = g1 * p1/p2
    xx_guess = tf.where(y<0.0,xx_l0,xx_else)
    xx = xx_guess
    tmp = xx*0.0

    def body(xx,xxold,y):
      xxold=xx
      f   = xx * tf.math.exp(-2.0 * xx / 3.0)/(xx-2.0)
      fp  = (-2.0 * tf.math.exp(-2.0 * xx / 3.0)
            * (xx * xx-2.0 * xx + 3.0)/(3.0 * (xx - 2.0)**2))
      xx = (xx - (f - y) / fp)
      return [xx,xxold,y]

    def cond(xx,xxold,y):
       return tf.reduce_all(tf.less(tf.abs(xx-xxold),1.0E-12))

    xxx, _, _ = tf.while_loop(cond,body,[xx,tmp,y])

    xxx = tf.where(y<1000.0,xxx,xx_guess)
    xxx = tf.where(y>-1000.0,xxx,xx_guess)

    return xxx



# -----------------------------------------------------------------------------
# Exchange pieces
# -----------------------------------------------------------------------------

@tf.function
def _xlda(r: tf.Tensor) -> tf.Tensor:
    """LDA (Slater) exchange energy density of one spin channel with spin
    density r, per volume: -(3/4)(6/pi)^(1/3) r^(4/3)."""
    r_safe = tf.maximum(r, 1.0e-20)     #  prevent divide-by-zero / Inf
#    g_safe = tf.maximum(g, 0.0)         #  prevent sqrt of negative numbers

    rs = tf.pow((4.18879020478639 * r_safe), -1/3)
    return -0.5772520973386899 / rs * r_safe

@tf.function
def _xpbe(r: tf.Tensor, g: tf.Tensor) -> tf.Tensor:
    """PBE exchange energy density of one spin channel, per volume.

    r = rho_s, g = |grad rho_s|^2. LDA exchange times the PBE enhancement
    factor F(s) = 1 + kappa - kappa / (1 + mu s^2 / kappa), written as
    one rational function (kappa = 0.804; num and den below are this
    expression multiplied by 2 kappa = 1.608).
    """
    thirdm = -1.0 / 3.0
    fptrd  = 4.18879020478639
    c2     = 0.2605308805989240

    r_safe = tf.maximum(r, 1.0e-20)     #  prevent divide-by-zero / Inf
    g_safe = tf.maximum(g, 0.0)         #  prevent sqrt of negative numbers

    rs = (fptrd * r_safe) ** thirdm
    s  = c2 * tf.sqrt(g_safe) * rs / r_safe
    t2 = s * s

    num = (1.608 + 0.4989350490554192 * t2)
    den = (1.608 + 0.2765715349531149 * t2)

    return -0.5772520973386899 * r_safe * (num / den) / rs

@tf.function
def _range_sep_dfa_hirao(rho: tf.Tensor, ex_dfa: tf.Tensor, omega: float) -> tf.Tensor:
    """Short-range part of a semilocal exchange energy density (Iikura,
    Tsuneda, Yanai, Hirao scheme): ex_dfa times the LDA short-range
    attenuation factor with a GGA-modified Fermi momentum."""
    k_f  = (6.0 * math.pi**2 * rho) ** (1.0/3.0)
    ex_lda = _xlda(rho)
    k = tf.sqrt(ex_lda / ex_dfa) * k_f

    a = omega / (2.0 * k)
    c = _lrs_lda_f0(2.0 * a)

    return ex_dfa * c

# -----------------------------------------------------------------------------
# Correlation pieces  (B95 / B97)
# -----------------------------------------------------------------------------
def _lrs_lda_f0(x: tf.Tensor) -> tf.Tensor:
    """Attenuation function of the short-range LDA exchange, with series
    expansions for small (x < 0.15) and large (x > 4) arguments."""
    SRPI = 1.77245385090551602729816748334114518
    L0 = +1.0
    L1 = -4.0 / 3.0 * SRPI
    L2 = +2.0
    L4 = -2.0 / 3.0
    U1 = +1.0 / 9.0
    U2 = -1.0 / 60.0
    U3 = +1.0 / 420.0
    U4 = -1.0 / 3240.0
    U5 = +1.0 / 27720.0
    U6 = -1.0 / 262080.0
    U7 = +1.0 / 2721600.0
    U8 = -1.0 / 4626720.0
    U9 = +1.0 / 2585520.0

    f0_015 = (((L4 * x) * x + L2) * x + L1) * x + L0
    x2i = x**(-2.0)
    f0_4  = ((((((((U9 * x2i + U8) * x2i + U7) * x2i + U6)
                 * x2i + U5) * x2i + U4)
                * x2i + U3) * x2i + U2) * x2i + U1) * x2i
    f0_else = (1.0 - 2.0 / 3.0 * x *
               (2.0 * SRPI * tf.math.erf(x**(-1.0)) - 3.0 * x + x**3.0
                + (2.0 * x - x**3.0) * tf.math.exp(-x**(-2.0))))

    cond_x015 = x < 0.15
    cond_4x = x > 4.0

    f0 = tf.where(cond_x015, f0_015, f0_else)
    f0 = tf.where(cond_4x, f0_4, f0)
    return f0

@tf.function
def _b95(
    scal_opp: TfFloat,
    scal_ss: TfFloat,
    c_ss: TfFloat,
    c_opp: TfFloat,
    r_a_: tf.Tensor,
    g_aa: tf.Tensor,
    r_b_: tf.Tensor,
    g_bb: tf.Tensor,
    t_a: tf.Tensor,
    t_b: tf.Tensor
) -> tf.Tensor:
    """B95 correlation energy density per volume.

    Opposite spin: PW92 LDA correlation of the pair, damped by
    1 / (1 + c_opp (s_a^2 + s_b^2)). Same spin: PW92 of each fully
    polarized channel times (1 + c_ss s^2)^-2 times D_s / D_s^UEG.
    Returns scal_ss * (E_aa + E_bb) + scal_opp * E_ab.
    """
    r_a = _rho_safe(r_a_)
    r_b = _rho_safe(r_b_)
    rho = r_a + r_b

    # Spin-polarization
    x = (3.0 / (4.0 * math.pi * rho)) ** (1.0/6.0)
    zeta = (r_a - r_b) / rho

    # LDA correlation baseline for total density
    lr_ab = _cpwlda(1.0, rho, x, zeta)

    # Spin-up only LDA correlation
    x_up = (3.0 / (4.0 * math.pi * r_a)) ** (1.0/6.0)
    lr_a_z = _cpwlda(1.0, r_a, x_up, 1.0)

    # Spin-down only LDA correlation
    x_dn = (3.0 / (4.0 * math.pi * r_b)) ** (1.0/6.0)
    lr_b_z = _cpwlda(1.0, r_b, x_dn, 1.0)

    ec_opp_lda = lr_ab - lr_a_z - lr_b_z

    ec_opp_fac = 1.0 / (1.0 + c_opp * (g_aa * _inv_r83(r_a) + g_bb * _inv_r83(r_b)))
   # ec_opp_fac = 1.0 / (   1.0 + c_opp * (g_aa / (r_a ** (8.0/3.0)) + g_bb / (r_b ** (8.0/3.0))     ))

    ec_opp = ec_opp_lda * ec_opp_fac

    ec_aa_d_fac = 2.0 * t_a - g_aa / (4.0 * r_a)
    da_ueg = 0.6 * (6.0 * math.pi**2)**(2.0/3.0) * _inv_r53(r_a)**(-1)
    #da_ueg = 3.0 / 5.0 * (6.0 * math.pi**2) ** (2.0/3.0) * r_a ** (5.0/3.0)
    ec_aa_d_fac = _safe_div(ec_aa_d_fac, da_ueg)
    #ec_aa_d_fac = ec_aa_d_fac / da_ueg
    ec_aa_fac   = (1.0 + c_ss * g_aa * _inv_r83(r_a)) ** (-2.0)
    #ec_aa_fac = (1.0 + c_ss * g_aa / (r_a ** (8.0/3.0))) ** (-2.0)
    ec_aa = lr_a_z * ec_aa_fac * ec_aa_d_fac

    ec_bb_d_fac = 2.0 * t_b - g_bb / (4.0 * r_b)
    db_ueg = 0.6 * (6.0 * math.pi**2)**(2.0/3.0) * _inv_r53(r_b)**(-1)
    #db_ueg = 3.0 / 5.0 * (6.0 * math.pi**2) ** (2.0/3.0) * r_b ** (5.0/3.0)
   # ec_bb_d_fac = ec_bb_d_fac / db_ueg
    ec_bb_d_fac = _safe_div(ec_bb_d_fac, db_ueg)
    ec_bb_fac   = (1.0 + c_ss * g_bb * _inv_r83(r_b)) ** (-2.0)
    #ec_bb_fac = (1.0 + c_ss * g_bb / (r_b ** (8.0/3.0))) ** (-2.0)
    ec_bb = lr_b_z * ec_bb_fac * ec_bb_d_fac

    return scal_ss * (ec_aa + ec_bb) + scal_opp * ec_opp

@tf.function
def _b97(
    scal_opp_: tf.Tensor,
    scal_ss_: tf.Tensor,
    c_ss_: tf.Tensor,
    c_opp_: tf.Tensor,
    r_a_: tf.Tensor,
    g_aa: tf.Tensor,
    r_b_: tf.Tensor,
    g_bb: tf.Tensor,
    t_a: tf.Tensor,
    t_b: tf.Tensor
) -> tf.Tensor:
    """B97-type correlation energy density per volume (OS + SS).

    Opposite spin: e_c^LDA,ab * sum_k scal_opp[k] u_opp^k, k = 0..5,
        u_opp = c_opp (s_a^2 + s_b^2) / (1 + c_opp (s_a^2 + s_b^2)),
        s_s^2 = g_ss / rho_s^(8/3), e_c^LDA,ab = e_c^PW92(rho_a, rho_b)
        minus the two fully polarized single channel parts.
    Same spin (per channel s): e_c^PW92(rho_s, 0) * D_s / D_s^UEG *
        [sum_k scal_ss[k] u_s^k, k = 0..5, + scal_ss[6] u_s / (1 + c_ss s_s^2)],
        u_s = c_ss s_s^2 / (1 + c_ss s_s^2),
        D_s = 2 tau_s - g_ss / (4 rho_s)  (self-correlation correction).
    scal_opp has 6 entries, scal_ss 7; c_ss and c_opp are 1-element tensors.
    """
    r_a = _rho_safe(r_a_)
    r_b = _rho_safe(r_b_)
    rho = r_a + r_b

    # x = sqrt(r_s), the PW92 variable
    x = (3.0 / (4.0 * math.pi * rho)) ** (1.0/6.0)
    zeta = (r_a - r_b) / rho

    lr_ab = _cpwlda(1.0, rho, x, zeta)

    x_up = (3.0 / (4.0 * math.pi * r_a)) ** (1.0/6.0)
    lr_a_z = _cpwlda(1.0, r_a, x_up, 1.0)

    x_dn = (3.0 / (4.0 * math.pi * r_b)) ** (1.0/6.0)
    lr_b_z = _cpwlda(1.0, r_b, x_dn, 1.0)

    ec_opp_lda = lr_ab - lr_a_z - lr_b_z

    c_opp = c_opp_[0]
    inv_r83_a = _inv_r83(r_a)         # ▲ guarded inverse powers
    inv_r83_b = _inv_r83(r_b)
    ec_opp_fac = c_opp * (g_aa * inv_r83_a + g_bb * inv_r83_b)
    ec_opp_fac = ec_opp_fac / (1.0 + ec_opp_fac)
    #ec_opp_fac = ( c_opp * (  g_aa / (r_a ** (8.0/3.0)) + g_bb / (r_b ** (8.0/3.0)) ) / (
           # 1.0 + c_opp * (  g_aa / (r_a ** (8.0/3.0)) + g_bb / (r_b ** (8.0/3.0)))))

    scal_opp = tf.unstack(scal_opp_)
    ec_opp = ec_opp_lda * (
        scal_opp[0] + scal_opp[1] * ec_opp_fac +
        scal_opp[2] * ec_opp_fac**2 +
        scal_opp[3] * ec_opp_fac**3 +
        scal_opp[4] * ec_opp_fac**4 +
        scal_opp[5] * ec_opp_fac**5
    )

    c_ss = c_ss_[0]
    K         = 0.6 * (6.0 * math.pi**2)**(2.0/3.0)

    da_ueg = K * tf.maximum(tf.pow(r_a, 5.0/3.0), _DENOM_FLOOR2)   # ▲ floor
    ec_aa_d_fac = _safe_div(2.0 * t_a - g_aa / (4.0 * r_a), da_ueg)  # ▲

    ec_aa_fac     = (c_ss * g_aa * inv_r83_a) / (1.0 + c_ss * g_aa * inv_r83_a)
    ec_aa_fac_mix = ec_aa_fac / (1.0 + c_ss * g_aa * inv_r83_a)

    #da_ueg = 3.0 / 5.0 * (6.0 * math.pi**2) ** (2.0/3.0) * r_a ** (5.0/3.0)
    #ec_aa_d_fac = (2.0 * t_a - g_aa / (4.0 * r_a)) / da_ueg

    #ec_aa_fac = (
    #    (c_ss * g_aa / (r_a ** (8.0/3.0))) /
    #    (1.0 + c_ss * g_aa / (r_a ** (8.0/3.0))))
    #ec_aa_fac_mix = (
    #    (c_ss * g_aa / (r_a ** (8.0/3.0))) /
    #    (1.0 + c_ss * g_aa / (r_a ** (8.0/3.0)))**2 )

    scal_ss = tf.unstack(scal_ss_)
    ec_aa = lr_a_z * ec_aa_d_fac * (
        scal_ss[0] + scal_ss[1] * ec_aa_fac +
        scal_ss[2] * ec_aa_fac**2 +
        scal_ss[3] * ec_aa_fac**3 +
        scal_ss[4] * ec_aa_fac**4 +
        scal_ss[5] * ec_aa_fac**5 +
        scal_ss[6] * ec_aa_fac_mix
    )
    db_ueg = K * tf.maximum(tf.pow(r_b, 5.0/3.0), _DENOM_FLOOR2)   # ▲
    ec_bb_d_fac = _safe_div(2.0 * t_b - g_bb / (4.0 * r_b), db_ueg)  # ▲

    ec_bb_fac     = (c_ss * g_bb * inv_r83_b) / (1.0 + c_ss * g_bb * inv_r83_b)
    ec_bb_fac_mix = ec_bb_fac / (1.0 + c_ss * g_bb * inv_r83_b)

    #db_ueg = 3.0 / 5.0 * (6.0 * math.pi**2) ** (2.0/3.0) * r_b ** (5.0/3.0)
    #ec_bb_d_fac = (2.0 * t_b - g_bb / (4.0 * r_b)) / db_ueg

    #ec_bb_fac = (
      #  (c_ss * g_bb / (r_b ** (8.0/3.0))) /
      #  (1.0 + c_ss * g_bb / (r_b ** (8.0/3.0))))
    #ec_bb_fac_mix = (
    #    (c_ss * g_bb / (r_b ** (8.0/3.0))) /
    #    (1.0 + c_ss * g_bb / (r_b ** (8.0/3.0)))**2)
    ec_bb = lr_b_z * ec_bb_d_fac * (
        scal_ss[0] + scal_ss[1] * ec_bb_fac +
        scal_ss[2] * ec_bb_fac**2 +
        scal_ss[3] * ec_bb_fac**3 +
        scal_ss[4] * ec_bb_fac**4 +
        scal_ss[5] * ec_bb_fac**5 +
        scal_ss[6] * ec_bb_fac_mix
    )

    return ec_aa + ec_bb + ec_opp

@tf.function
def _cpwlda(scal: float, rho: tf.Tensor, x: tf.Tensor, zeta: tf.Tensor) -> tf.Tensor:
    """Perdew-Wang 1992 LDA correlation energy density per volume.

    rho total density, x = sqrt(r_s), zeta spin polarization. Returns
    scal * rho * eps_c(r_s, zeta). Parameter sets: a* spin stiffness
    (alpha_c), f* fully polarized, p* unpolarized gas.
    """
    a1 = 0.0168869
    a2 = 0.11125
    a3 = 10.357
    a4 = 3.6231
    a5 = 0.88026
    a6 = 0.49671

    f1 = 0.01554535
    f2 = 0.20548
    f3 = 14.1189
    f4 = 6.1977
    f5 = 3.3662
    f6 = 0.62517

    p1 = 0.0310907
    p2 = 0.21370
    p3 = 7.5957
    p4 = 3.5876
    p5 = 1.6382
    p6 = 0.49294

    c1 = 0.5848223622634646
    # zeta may be a Python float (1.0 for the fully polarized terms in
    # _b95/_b97); give it the dtype of rho so float64 inputs work too.
    # For float32 inputs this is identical to the previous behaviour.
    zeta = tf.cast(zeta, rho.dtype)
    zeta = tf.clip_by_value(zeta, -1.0 + _EPS_ZETA, 1.0 - _EPS_ZETA)

    t1 = 1.0 + zeta
    #t2 = t1 ** (1.0 / 3.0)
    t2  = tf.pow(t1 + _EPS_THETA, 1.0/3.0)
    t4 = 1.0 - zeta
    t5  = tf.pow(t4 + _EPS_THETA, 1.0/3.0)
    #t5 = t4 ** (1.0 / 3.0)
    ff = (9.0 / 8.0) * (t2 * t1 + t5 * t4 - 2.0) / c1

    t10 = x * x
    t23 = 1.0 / x

    t27 = tf.math.log(
        1.0 + 1.0 / a1 / (a3 + (a4 + (a5 + a6 * x) * x) * x) * t23 / 2.0
    )
    alpha = 2.0 * a1 * (1.0 + a2 * t10) * t27

    t44 = tf.math.log(
        1.0 + 1.0 / f1 / (f3 + (f4 + (f5 + f6 * x) * x) * x) * t23 / 2.0
    )
    epsf = -2.0 * f1 * (1.0 + f2 * t10) * t44

    t62 = tf.math.log(
        1.0 + 1.0 / p1 / (p3 + (p4 + (p5 + p6 * x) * x) * x) * t23 / 2.0
    )
    epsp = -2.0 * p1 * (1.0 + p2 * t10) * t62

    t65 = zeta * zeta
    t66 = t65 * t65
    eps = epsp + ff * t66 * (epsf - epsp) + alpha * ff * c1 * (-(t66) + 1.0)
    return scal * rho * eps

