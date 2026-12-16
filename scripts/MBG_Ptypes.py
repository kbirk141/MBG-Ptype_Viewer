import numpy as np
import xarray as xr


class MBG_Ptypes:

    @staticmethod
    def executeProbRA(PETotal, PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW, T):
        ne_mag = -NETotalWB

        ProbRASurfacewarm = xr.where(PETotal > 3.0, 100.0, 0.0)
        ProbRA = xr.where(
            PETotalAloftWB == 0,
            ProbRASurfacewarm,
            (-2.1 * ne_mag) + 458.0 + (0.2 * PETotalAloftWB),
        )
        ProbRA = np.clip(ProbRA, 0.0, 100.0)
        ProbRA = xr.where(PETotal < 5.0, 0.2 * PETotal * ProbRA, ProbRA)

        ProbRA = xr.where((PETotalAloftWB > 0) & (T > 273.15), 100.0, ProbRA)
        ProbRA = xr.where((PETotal < 2.0) & (SFCTW < 274.35), 0.0, ProbRA)
        ProbRA = xr.where(SFCTW >= 274.82, 100.0, ProbRA)

        # Boost liquid probability when ice nuclei aloft are absent
        adjustment = 100.0 - ProbICE
        ProbRA = ProbRA + adjustment

        ProbRA = xr.where(T <= 273.15, 0.0, ProbRA)
        ProbRA = np.clip(ProbRA, 0.0, 100.0)

    #    return xr.where(TP >= 0.001, ProbRA, 0.0)
        return xr.where((TP >= 0.005) & (ProbRA >= 15), ProbRA, 0.0)
    

    @staticmethod
    def executeRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, SFCTW):
        NonProbRASum = ProbSN + ProbFZRA + ProbPL
        raw_sum = ProbRA + NonProbRASum
        AllProb = xr.where(raw_sum > 0, raw_sum, 1.0)

        ProbRA_adj = xr.where((ProbRA > NonProbRASum) | (ProbRA >= 20.0), ProbRA, 0.0)
        return xr.where(ProbRA_adj > 0, (ProbRA_adj / AllProb) * TP, 0.0)

    @staticmethod
    def executeProbFZRA(PETotal, PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW, T):
        ne_mag = -NETotalWB

        ProbFZRA = (-2.1 * ne_mag) + 458.0 + (0.2 * PETotal) #PETotalAloftWB)
        ProbFZRA = np.clip(ProbFZRA, 0.0, 100.0)

        ProbFZRA = xr.where(PETotalAloftWB < 5.0, 0.2 * PETotalAloftWB * ProbFZRA, ProbFZRA)
        ProbFZRA = xr.where((PETotalAloftWB <= 1.0) & (SFCTW < 274.82), 0.0, ProbFZRA)

        adjustment = 100.0 - ProbICE
        ProbFZRA = ProbFZRA + adjustment

        ProbFZRA = xr.where(SFCTW > 273.15, 0.0, ProbFZRA)
        ProbFZRA = xr.where((SFCTW <= 273.15) & (T > 273.15), ProbFZRA / 2.0, ProbFZRA)
        ProbFZRA = xr.where(T >= 274.81, 0.0, ProbFZRA)
        ProbFZRA = np.clip(ProbFZRA, 0.0, 100.0)

      #  return xr.where(TP > 0.001, ProbFZRA, 0.0)
        return xr.where((TP >= 0.005) & (ProbFZRA >= 15), ProbFZRA, 0.0)

    @staticmethod
    def executeFZRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, Wind, Tw):
        Twc = Tw - 273.15
        mag = Wind

        # Wind speed factor (kts) and Wet-bulb factor (Celsius)
        ILRv = (0.0014 * (mag ** 2)) + (0.0027 * mag) + 0.7574
        ILRtw = (-0.0071 * (Twc ** 3)) - (0.1039 * (Twc ** 2)) - (0.3981 * Twc) + 0.5545

        # Precipitation rate factor (guarded against 0 ** negative power)
        safe_TP = np.clip(TP, 1e-6, None)
        ILRP = xr.where(TP > 0.001, 0.1395 * (safe_TP ** -0.541), 0.0)

        ILR = (0.79 * ILRP) + (0.20 * ILRtw) + (0.01 * ILRv)

        mask1 = (ILRtw > 0.0) & (Twc > -0.35)
        mask2 = (ILRtw > 0.0) & (Twc <= -0.35) & (mag > 12.0)

        ILR = xr.where(mask1, (0.70 * ILRP) + (0.29 * ILRtw) + (0.01 * ILRv), ILR)
        ILR = xr.where(mask2, (0.73 * ILRP) + (0.01 * ILRtw) + (0.26 * ILRv), ILR)
        ILR = np.clip(xr.where(ILRtw <= 0.0, 0.0, ILR), None, 3.0)

        TP_valid = xr.where(TP < 0.005, 0.0, TP)
        Ice = ILR * TP_valid

        raw_sum = ProbSN + ProbRA + ProbFZRA + ProbPL
        AllProb = xr.where(raw_sum > 0, raw_sum, 1.0)

        FZRAAmountflat = xr.where(ProbFZRA > 0, (ProbFZRA / AllProb) * Ice, 0.0)

        # Convert flat ice to radial ice
        return FZRAAmountflat * 0.394

    @staticmethod
    def executeProbSN(PETotal, PETotalAloftWB, ProbICE, TP, SFCTW):
        ProbSN = np.clip(1540.0 * np.exp(-0.29 * PETotal), 0.0, 100.0)
        ProbSN = np.clip((ProbICE / 100.0) * ProbSN, 0.0, 100.0)

        ProbSN = xr.where((PETotalAloftWB > 0) & (SFCTW > 273.15), ProbSN * 0.5, ProbSN)
        ProbSN = xr.where(SFCTW > 274.82, 0.0, ProbSN)

      #  return xr.where(TP > 0.001, ProbSN, 0.0)
        return xr.where((TP >= 0.005) & (ProbSN >= 15), ProbSN, 0.0)


    @staticmethod
    def executeSNAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, SFCTW):
        NonProbSNSum = ProbRA + ProbFZRA + ProbPL
        raw_sum = ProbSN + NonProbSNSum
        AllProb = xr.where(raw_sum > 0, raw_sum, 1.0)

        ProbSN_adj = xr.where((ProbSN > NonProbSNSum) | (ProbSN >= 50.0), ProbSN, 0.0)

        snowRatio = 10.0
        SNAmount = xr.where(ProbSN_adj > 0, (ProbSN_adj / AllProb) * TP * snowRatio, 0.0)

        SNAmount = xr.where(
            SFCTW > 274.50,
            0.0,
            xr.where(
                SFCTW > 273.65,
                SNAmount / 4.0,
                xr.where(SFCTW > 273.15, SNAmount / 2.0, SNAmount),
            ),
        )
        return SNAmount

    @staticmethod
    def executeProbPL(PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW):
        ne_mag = -NETotalWB

        ProbPL = (2.3 * ne_mag) - (42.0 * np.log(PETotalAloftWB + 1.0)) + 3.0
        ProbPL = np.clip(xr.where(PETotalAloftWB < 0.01, 0.0, ProbPL), 0.0, 100.0)
        ProbPL = np.clip((ProbICE / 100.0) * ProbPL, 0.0, 100.0)

     #   return xr.where(TP > 0.005, ProbPL, 0.0)
        return xr.where((TP >= 0.005) & (ProbPL >= 15), ProbPL, 0.0)

    @staticmethod
    def executePLAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        ProbPL_adj = xr.where(ProbPL < 1.0, 0.0, ProbPL)
        raw_sum = ProbSN + ProbRA + ProbFZRA + ProbPL_adj
        AllProb = xr.where(raw_sum > 0, raw_sum, 1.0)

        PLAmount = xr.where(ProbPL_adj > 0, (ProbPL_adj / AllProb) * TP * 2.0, 0.0)
        return xr.where(PLAmount < 0.05, 0.0, PLAmount)

    # --- Generalized Dominant & Mix Helpers ---

    @staticmethod
    def _dominant_single(target, others, TP):
        return xr.where((target > 0) & (target >= 2.0 * sum(others)), TP, 0.0)

    @staticmethod
    def _dominant_mix(included, excluded, TP):
        has_prob = included[0] > 0
        for p in included[1:]:
            has_prob = has_prob | (p > 0)
        mask = has_prob

        for i in range(len(included)):
            for j in range(len(included)):
                if i != j:
                    mask = mask & (included[i] <= 2.0 * included[j])

        for inc in included:
            for exc in excluded:
                mask = mask & (inc >= 1.5 * exc)

        return xr.where(mask, TP, 0.0)

    # --- Single Dominant P-Types ---

    @classmethod
    def executeDominantRAPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_single(ProbRA, [ProbSN, ProbFZRA, ProbPL], TP)

    @classmethod
    def executeDominantSNPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_single(ProbSN, [ProbRA, ProbFZRA, ProbPL], TP)

    @classmethod
    def executeDominantFZRAPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_single(ProbFZRA, [ProbSN, ProbRA, ProbPL], TP)

    @classmethod
    def executeDominantPLPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_single(ProbPL, [ProbSN, ProbFZRA, ProbRA], TP)

    # --- Two-Way Mixes ---

    @classmethod
    def executeDominantFZRAPLMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbFZRA, ProbPL], [ProbSN, ProbRA], TP)

    @classmethod
    def executeDominantSNPLMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbSN, ProbPL], [ProbFZRA, ProbRA], TP)

    @classmethod
    def executeDominantSNFZRAMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbSN, ProbFZRA], [ProbPL, ProbRA], TP)

    @classmethod
    def executeDominantRASNMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbSN], [ProbFZRA, ProbPL], TP)

    @classmethod
    def executeDominantRAPLMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbPL], [ProbFZRA, ProbSN], TP)

    @classmethod
    def executeDominantRAFZRAMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbFZRA], [ProbPL, ProbSN], TP)

    # --- Three-Way Mixes ---

    @classmethod
    def executeDominantSNFZRAPLMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbSN, ProbFZRA, ProbPL], [ProbRA], TP)

    @classmethod
    def executeDominantRASNPLMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbSN, ProbPL], [ProbFZRA], TP)

    @classmethod
    def executeDominantRASNFZRAMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbSN, ProbFZRA], [ProbPL], TP)

    @classmethod
    def executeDominantRAPLFZRAMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbPL, ProbFZRA], [ProbSN], TP)

    # --- Four-Way Mix & Catch-All ---

    @classmethod
    def executeDominantRASNPLFZRAMixPtype(cls, ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        return cls._dominant_mix([ProbRA, ProbSN, ProbFZRA, ProbPL], [], TP)

    @staticmethod
    def executeDominantMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
        is_single_dom = (
            (ProbRA >= 2.0 * (ProbSN + ProbFZRA + ProbPL))
            | (ProbSN >= 2.0 * (ProbRA + ProbFZRA + ProbPL))
            | (ProbFZRA >= 2.0 * (ProbSN + ProbRA + ProbPL))
            | (ProbPL >= 2.0 * (ProbSN + ProbFZRA + ProbRA))
        )
        return xr.where(~is_single_dom, TP, 0.0)
