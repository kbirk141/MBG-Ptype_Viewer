import numpy as np
import xarray as xr

class MBG_Ptypes:
       def executeProbRA(PETotal, PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW, T):
  
            NETotalWB=NETotalWB*-1
    
            # ProbRA = (-1.7705*NETotalWB + 278.36 + (0.25*PETotal))
            ProbRASurfacewarm = xr.where(PETotal>3, 100, 0)
            ProbRA = xr.where(PETotalAloftWB == 0, ProbRASurfacewarm, (-2.1*NETotalWB + 458 + (0.2*PETotalAloftWB)))
            #  ProbRA = (-2.1*NETotalWB + 458 + (0.2*PETotalAloftWB))

            # ProbRA = numpy.where((PETotal > 2.0), 100,0)
        
           # ProbRA[ProbRA > 100] = 100
            ProbRA = xr.where(ProbRA>100, 100, ProbRA)
       
           # ProbRA[ProbRA < 0] = 0
            ProbRA = xr.where(ProbRA<0, 0, ProbRA)
            
            ProbRA = xr.where((PETotal < 5.0), (0.2*PETotal *ProbRA), ProbRA)    
    
            # ProbRA = np.where(np.logical_and(np.less_equal(PETotalAloftWB, 1), np.less(SFCTemp, 274.82)), 0, ProbRA)
         
    
        #    ProbRA = np.where(np.logical_and(np.greater(PETotalAloftWB, 0), np.greater(SFCTW, 273.15)), 100, ProbRA)  
     
            ProbRA = xr.where(np.logical_and(np.greater(PETotalAloftWB, 0), np.greater_equal(T, 273.15)), 100, ProbRA)
             
#            mask = (PETotalAloftWB < 0.01 & PETotal <2 & SFCTW < 274.35)
            #mask2 = PETotal < 2
#            ProbRA = xr.where(mask, 0, ProbRA)
            ProbRA = xr.where(np.logical_and(np.less(PETotal, 2), np.less(SFCTW, 274.35)), 0, ProbRA)      
    
            ProbRA = xr.where(SFCTW>=274.82, 100, ProbRA)       
            # ProbRA = numpy.where((PETotal >=10), 100, ProbRA)
    
            # ProbRA = numpy.where((SFCTemp>=275), 100, ProbRA)
        
            #ProbICEmax = numpy.where(ProbICE > BGProbIce3hr, ProbICE, BGProbIce3hr)   
                
            Adjustment = -1 * ProbICE + 100  
            ProbRA = ProbRA + Adjustment 
    
            ProbRA = xr.where(T<=273.15, 0, ProbRA)   
    
          #  ProbRA[ProbRA < 0] = 0       
           # ProbRA[ProbRA > 100] = 100 
            ProbRA = xr.where(ProbRA>100, 100, ProbRA)
            ProbRA = xr.where(ProbRA<0, 0, ProbRA)
            
            ProbRA = xr.where(TP>=0.001, ProbRA, 0)   
        
            return ProbRA 


       def executeRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, SFCTW):#, BGEnergyRatio):

            NonProbRASum = ProbSN + ProbFZRA + ProbPL

            AllProb = xr.where(ProbSN + ProbRA + ProbFZRA + ProbPL > 0, ProbSN + ProbRA + ProbFZRA + ProbPL, 1)

            ProbRA = xr.where((ProbRA > NonProbRASum), ProbRA, np.where((ProbRA < 20), 0, ProbRA))

            RAAmount = xr.where((ProbRA>0), (ProbRA/AllProb) * TP, 0)

            return RAAmount



       def executeProbFZRA(PETotal, PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW, T):
    
            NETotalWB=NETotalWB*-1
    
            #  ProbFZRA = (-1.7705*NETotalWB + 278.36 + (0.25*PETotalAloftWB))
            ProbFZRA = (-2.1*NETotalWB + 458 + (0.2*PETotalAloftWB))
      
           # ProbFZRA[ProbFZRA > 100] = 100
           # ProbFZRA[ProbFZRA < 0] = 0

            ProbFZRA = xr.where(ProbFZRA>100, 100, ProbFZRA)

            ProbFZRA = xr.where(ProbFZRA<0, 0, ProbFZRA)
            
            ProbFZRA = xr.where((PETotalAloftWB < 5.0), (0.2*PETotalAloftWB*ProbFZRA), ProbFZRA)    
    
            ProbFZRA = xr.where(np.logical_and(np.less_equal(PETotalAloftWB, 1), np.less(SFCTW, 274.82)), 0, ProbFZRA)
    
            # ProbFZRA = numpy.where(numpy.logical_and((PETotal >=10), (PETotalAloftWB <=1)), 100, ProbFZRA)         
            # ProbFZRA = numpy.where(numpy.logical_and(numpy.greater(PEA, 0), numpy.equal(NETotalWB, 0), numpy.greater(T, 32)), 100, ProbFZRA)        
            #ProbICEmax = numpy.where(ProbICE > BGProbIce3hr, ProbICE, BGProbIce3hr)   
        
            Adjustment = -1 * ProbICE + 100  
            ProbFZRA = ProbFZRA + Adjustment 
  
            ProbFZRA = xr.where(SFCTW>273.15, 0, ProbFZRA)          
            ProbFZRA = xr.where(np.logical_and((SFCTW<=273.15), (T>273.15)), ProbFZRA/2 ,ProbFZRA)
            ProbFZRA = xr.where(T>=274.81, ProbFZRA*0, ProbFZRA)
                             
   
           # ProbFZRA[ProbFZRA < 0] = 0       
           # ProbFZRA[ProbFZRA > 100] = 100
            ProbFZRA = xr.where(ProbFZRA>100, 100, ProbFZRA)

            ProbFZRA = xr.where(ProbFZRA<0, 0, ProbFZRA)
    
            ProbFZRA = xr.where(TP>0.001, ProbFZRA, 0)  
            # ProbFZRA = ProbFZRA * POP/100     
            
            return ProbFZRA 



       def executeFZRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, Wind, Tw):
            Twc = Tw -273.15
            mag = Wind
            #Wind Speed factor (kts)    
            ILRv = (0.0014*(mag**2)) + (0.0027 * mag) + 0.7574
    
            #Twc = calcWetBulb(T, Td, staticTopo)     
              #Wet Bulb factor (Celsius) 
            ILRtw = (-0.0071 * (Twc**3)) - (0.1039*(Twc**2)) - (0.3981*Twc) + 0.5545
    
            # Mask = TP>= 0.001
            exp = xr.where(TP>0.001, -0.541, 1) 
            ILRP = xr.where(TP>0.001, (0.1395 * (TP) ** exp), 0)

            ILR = (0.79 * ILRP) + (0.20 * ILRtw) + (0.01 * ILRv)
         #   print("ILRV", Twc)
                
                #For different Tw values and wind speeds the ILR ratio changes
                #Loop through the GFE grid to check for these and recalculated 
                #with slight difference equation if the conditions are meant
            mask1 = (ILRtw > 0.00) & (Twc > -0.35) 
            mask2 = (ILRtw > 0.00) & (Twc <= -0.35) & (mag > 12) 
                #ILR = where(logical_and(ILRtw > 0.00, Twc > -0.35), (0.70*ILRP) + (0.29*ILRtw) + (0.01*ILRv), ILR)
                #ILR = where(logical_and(logical_and(ILRtw > 0.00, Twc <= -0.35), mag > 12), (0.73 *ILRP) + (0.01*ILRtw) + (0.26*ILRv), ILR)

            ILR = xr.where(mask1,((0.70*ILRP) + (0.29*ILRtw) + (0.01*ILRv)), ILR)
            ILR = xr.where(mask2,((0.73 *ILRP) + (0.01*ILRtw) + (0.26*ILRv)), ILR)
            ILR = xr.where(ILRtw<=0.00, 0, ILR)
                
          #  ILR[mask1] = ((0.70*ILRP) + (0.29*ILRtw) + (0.01*ILRv))[mask1]
           # ILR[mask2] = ((0.73 *ILRP) + (0.01*ILRtw) + (0.26*ILRv))[mask2]
         #   ILR[ILRtw <= 0.00] = 0
            
                #Now that we have the hourly ice ratio we need to multiply by
                #the hourly precipitation rate or amount to get the hourly
                #ice amounts (this will be flat ice amount)
                #
                # Removed the 0.5 below per discussion with Brian Barjenbruch on Dec 4
                ##### The 0.5 is a factor to handle runoff. From the FRAT2 tool - Over
                ###### what % of the QPF grid duration do you numpy.expect the bulk of the QPF to fall?
           # ILR[ILR > 3] = 3
            ILR = xr.where(ILR>3, 3, ILR)
    
            #TP[TP < 0.005] = 0
            TP = xr.where(TP<0.005, 0, TP)                  
            Ice = ILR * TP    
    
           # ProbFZRA = np.where(ProbFZRA < 20, 0, ProbFZRA)

            AllProb = xr.where(ProbSN + ProbRA + ProbFZRA + ProbPL > 0, ProbSN + ProbRA + ProbFZRA + ProbPL, 1)
    
            FZRAAmountflat = xr.where((ProbFZRA>0), (ProbFZRA/(AllProb)) * Ice, 0)

            #convert flat ice to radial ice by multipling by 0.394. 11/28/2026
            FZRAAmount = FZRAAmountflat * 0.394
            
            return FZRAAmount 



       def executeProbSN(PETotal, PETotalAloftWB, ProbICE, TP, SFCTW):
    
            #   ProbSN = (-12.803*(PETotal) + 271.6)
            ProbSN = 1540*np.exp(-(0.29*PETotal))
            
            # ProbSN[PETotal <= 13.5] = 100
            # ProbSN[PETotal> 20.0] = 0           

            #    Mask =((PETotalAloftWB > 0) & (SFCTemp > 273.15))
            #   ProbSN[Mask] = (-26.5*(SFCTemp) + 949)[Mask]  
               
            #    Mask =((PETotalAloftWB > 5) & (SFCTemp > 273.15))
            #   ProbSN[Mask] = 0  
  
            # ProbSN = numpy.where(SFCTemp>276, 0, ProbSN) 
   
 
            #ProbSN[ProbSN < 0] = 0       
           # ProbSN[ProbSN > 100] = 100

            ProbSN = xr.where(ProbSN>100, 100, ProbSN)
            ProbSN = xr.where(ProbSN<0, 0, ProbSN)
    
        
            #ProbICEmax = numpy.where(ProbICE > BGProbIce3hr, ProbICE, BGProbIce3hr)        
    
            ProbSN = (ProbICE/100)* ProbSN  
    
         #   ProbSN[ProbSN < 0] = 0       
          #  ProbSN[ProbSN > 100] = 100

            ProbSN = xr.where(ProbSN>100, 100, ProbSN)
            ProbSN = xr.where(ProbSN<0, 0, ProbSN)
    
            ProbSN = xr.where((PETotalAloftWB > 0), np.where((SFCTW >273.15), ProbSN*0.5, ProbSN),ProbSN)
    
            ProbSN = xr.where(SFCTW>274.82, 0, ProbSN)   
            ProbSN = xr.where(TP>0.001, ProbSN, 0)  
    
            return ProbSN




       def executeSNAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, SFCTW):
           NonProbSNSum = ProbRA + ProbFZRA + ProbPL
           raw_sum = ProbSN + NonProbSNSum
           AllProb = xr.where(raw_sum > 0, raw_sum, 1.0)
       
           # Zero out snow probability if it isn't the plurality and is below 50%
           ProbSN_adj = xr.where((ProbSN > NonProbSNSum) | (ProbSN >= 50), ProbSN, 0.0)
       
           snowRatio = 10.0
           SNAmount = xr.where(ProbSN_adj > 0, (ProbSN_adj / AllProb) * TP * snowRatio, 0.0)
       
           # Apply surface wet-bulb temperature (SFCTW) melting reductions cleanly
           SNAmount = xr.where(SFCTW > 274.50, 0.0,
                      xr.where(SFCTW > 273.65, SNAmount / 4.0,
                      xr.where(SFCTW > 273.15, SNAmount / 2.0, SNAmount)))
       
           return SNAmount
       
       
       def executeProbPL(PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW):
           # Convert negative energy to positive magnitude
           ne_mag = -NETotalWB
       
           ProbPL = (2.3 * ne_mag) - (42.0 * np.log(PETotalAloftWB + 1.0)) + 3.0
           ProbPL = xr.where(PETotalAloftWB < 0.01, 0.0, ProbPL)
           ProbPL = ProbPL.clip(min=0.0, max=100.0)
       
           # Scale by probability of ice crystals aloft
           ProbPL = ((ProbICE / 100.0) * ProbPL).clip(min=0.0, max=100.0)
       
           return xr.where(TP > 0.005, ProbPL, 0.0)
       
       
       def executePLAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           ProbPL_adj = xr.where(ProbPL < 1.0, 0.0, ProbPL)
           raw_sum = ProbSN + ProbRA + ProbFZRA + ProbPL_adj
           AllProb = xr.where(raw_sum > 0, raw_sum, 1.0)
       
           PLAmount = xr.where(ProbPL_adj > 0, (ProbPL_adj / AllProb) * TP * 2.0, 0.0)
           return xr.where(PLAmount < 0.05, 0.0, PLAmount)
       
       
       # --- Generalized Dominant & Mix Helpers ---
       
       def _dominant_single(target, others, TP):
           return xr.where((target > 0) & (target >= 2.0 * sum(others)), TP, 0.0)
       
       
       def _dominant_mix(included, excluded, TP):
           """
           Requires all 'included' p-types to be within a 2x factor of each other,
           and at least 1.5x greater than every 'excluded' p-type.
           """
           mask = xr.full_like(TP, True, dtype=bool)
       
           # Ensure at least one included p-type has non-zero probability
           has_prob = xr.zeros_like(TP, dtype=bool)
           for p in included:
               has_prob = has_prob | (p > 0)
           mask = mask & has_prob
       
           # Pairwise balance check among included types
           for i in range(len(included)):
               for j in range(len(included)):
                   if i != j:
                       mask = mask & (included[i] <= 2.0 * included[j])
       
           # Dominance check over excluded types
           for inc in included:
               for exc in excluded:
                   mask = mask & (inc >= 1.5 * exc)
       
           return xr.where(mask, TP, 0.0)
       
       
       # --- Single Dominant P-Types ---
       
       def executeDominantRAPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_single(ProbRA, [ProbSN, ProbFZRA, ProbPL], TP)
       
       def executeDominantSNPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_single(ProbSN, [ProbRA, ProbFZRA, ProbPL], TP)
       
       def executeDominantFZRAPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_single(ProbFZRA, [ProbSN, ProbRA, ProbPL], TP)
       
       def executeDominantPLPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_single(ProbPL, [ProbSN, ProbFZRA, ProbRA], TP)
       
       
       # --- Two-Way Mixes ---
       
       def executeDominantFZRAPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbFZRA, ProbPL], [ProbSN, ProbRA], TP)
       
       def executeDominantSNPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbSN, ProbPL], [ProbFZRA, ProbRA], TP)
       
       def executeDominantSNFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbSN, ProbFZRA], [ProbPL, ProbRA], TP)
       
       def executeDominantRASNMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbSN], [ProbFZRA, ProbPL], TP)
       
       def executeDominantRAPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbPL], [ProbFZRA, ProbSN], TP)
       
       def executeDominantRAFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbFZRA], [ProbPL, ProbSN], TP)
       
       
       # --- Three-Way Mixes ---
       
       def executeDominantSNFZRAPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbSN, ProbFZRA, ProbPL], [ProbRA], TP)
       
       def executeDominantRASNPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbSN, ProbPL], [ProbFZRA], TP)
       
       def executeDominantRASNFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbSN, ProbFZRA], [ProbPL], TP)
       
       def executeDominantRAPLFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbPL, ProbFZRA], [ProbSN], TP)
       
       
       # --- Four-Way Mix & Catch-All ---
       
       def executeDominantRASNPLFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           return _dominant_mix([ProbRA, ProbSN, ProbFZRA, ProbPL], [], TP)
       
       def executeDominantMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
           is_single_dom = (
               (ProbRA >= 2.0 * (ProbSN + ProbFZRA + ProbPL)) |
               (ProbSN >= 2.0 * (ProbRA + ProbFZRA + ProbPL)) |
               (ProbFZRA >= 2.0 * (ProbSN + ProbRA + ProbPL)) |
               (ProbPL >= 2.0 * (ProbSN + ProbFZRA + ProbRA))
           )
           return xr.where(~is_single_dom, TP, 0.0)



