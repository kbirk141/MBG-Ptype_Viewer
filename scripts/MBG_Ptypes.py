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
            
#            ProbRA = xr.where(TP>=0.001, ProbRA, 0)   
        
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
    
#            ProbFZRA = xr.where(TP>0.001, ProbFZRA, 0)  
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
#            ProbSN = xr.where(TP>0.001, ProbSN, 0)  
    
            return ProbSN



       def executeSNAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP, SFCTW):#, BGEnergyRatio):
    
            NonProbSNSum = ProbRA + ProbFZRA + ProbPL

            AllProb = xr.where(ProbSN + ProbRA + ProbFZRA + ProbPL > 0, ProbSN + ProbRA + ProbFZRA + ProbPL, 1)
           # AllProb = NonProbSNSum + ProbSN
  
            ProbSN = xr.where((ProbSN > NonProbSNSum), ProbSN, xr.where((ProbSN < 50), 0, ProbSN))
    
            snowRatio = 10 #executeSNRatioBlend(snoRatSPCsurface, snoRatEMCSREF)
    
            # snowRatio = numpy.where(BGEnergyRatio > 10, snowRatio/(BGEnergyRatio/10), snowRatio)
     
            #   snoRatEMCSREF = numpy.where(SFCTemp > 273.15, snoRatEMCSREF/2, snoRatEMCSREF)     
   
            SNAmount = xr.where((ProbSN>0), (ProbSN/AllProb) * TP * snowRatio, 0)
    
            # SNAmount = ProbSN * TP * snowRatio    
    
            SNAmount = xr.where(SFCTW > 273.15, SNAmount/2, SNAmount)
            SNAmount = xr.where(SFCTW > 273.65, SNAmount/4, SNAmount)
            SNAmount = xr.where(SFCTW > 274.5, 0, SNAmount)

            return SNAmount



       def executeProbPL(PETotalAloftWB, NETotalWB, ProbICE, TP, SFCTW):
    
            NETotalWB=NETotalWB*-1
    
            ProbPL= (2.3 * NETotalWB) - (42*np.log(PETotalAloftWB + 1)) + 3
 
           # ProbPL[PETotalAloftWB < 0.1] = 0

            ProbPL = xr.where(PETotalAloftWB < 0.01, 0, ProbPL)
    
            #  ProbPL = numpy.where(SFCTW>276, 0, ProbPL)     
    
       #     ProbPL[ProbPL < 0] = 0       
        #    ProbPL[ProbPL > 100] = 100

            ProbPL = xr.where(ProbPL>100, 100, ProbPL)
            ProbPL = xr.where(ProbPL<0, 0, ProbPL)
       
            #ProbICEmax = numpy.where(ProbICE > BGProbIce3hr, ProbICE, BGProbIce3hr)
    
            #ProbPL = (ProbICEmax/100)* ProbPL     
            ProbPL = (ProbICE/100)* ProbPL

          #  ProbPL[ProbPL < 0] = 0       
           # ProbPL[ProbPL > 100] = 100
            ProbPL = xr.where(ProbPL>100, 100, ProbPL)
            ProbPL = xr.where(ProbPL<0, 0, ProbPL)
    
#            ProbPL = xr.where(TP>0.001, ProbPL, 0)  
   
            return ProbPL  



       def executePLAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
    
            ProbPL = xr.where(ProbPL < 1, 0, ProbPL)

            AllProb = xr.where(ProbSN + ProbRA + ProbFZRA + ProbPL > 0, ProbSN + ProbRA + ProbFZRA + ProbPL, 1)
    
            PLAmount = xr.where((ProbPL>0), (ProbPL/(AllProb)) * TP * 2, 0)

            PLAmount = xr.where(PLAmount < 0.05, 0, PLAmount)
    
            return PLAmount 
       

       def executeDominantRAPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):

            NonProbRASum = ProbSN + ProbFZRA + ProbPL
            #NonProbSNSum = ProbRA + ProbFZRA + ProbPL
            #NonProbFZRASum = ProbSN + ProbRA + ProbPL
            #NonProbPLSum = ProbSN + ProbFZRA + ProbRA

            RAmax = xr.where(ProbRA >= 2*NonProbRASum, TP, 0)
            #SNmax = np.where(ProbSN > NonProbSNSum, np.where(TP>0.001, 200, 0),0)
            #FZRAmax = np.where(ProbFZRA > NonProbFZRASum, np.where(TP>0.001, 300, 0),0)
            #PLmax = np.where(ProbPL > NonProbPLSum, np.where(TP>0.001, 400, 0),0)
            
            #Sum = RAmax + SNmax + FZRAmax + PLmax

            #Mix = np.where(TP>0.001, np.where(Sum==0, 500, 0),0)

            return RAmax


       def executeDominantSNPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):

            #NonProbRASum = ProbSN + ProbFZRA + ProbPL
            NonProbSNSum = ProbRA + ProbFZRA + ProbPL
            #NonProbFZRASum = ProbSN + ProbRA + ProbPL
            #NonProbPLSum = ProbSN + ProbFZRA + ProbRA

            #RAmax = np.where(ProbRA > NonProbRASum, np.where(TP>0.001, 100, 0),0)
            SNmax = xr.where(ProbSN >= 2*NonProbSNSum, TP, 0)
            #FZRAmax = np.where(ProbFZRA > NonProbFZRASum, np.where(TP>0.001, 300, 0),0)
            #PLmax = np.where(ProbPL > NonProbPLSum, np.where(TP>0.001, 400, 0),0)

            #Sum = RAmax + SNmax + FZRAmax + PLmax

            #Mix = np.where(TP>0.001, np.where(Sum==0, 500, 0),0)

            return SNmax


       def executeDominantFZRAPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):

            #NonProbRASum = ProbSN + ProbFZRA + ProbPL
            #NonProbSNSum = ProbRA + ProbFZRA + ProbPL
            NonProbFZRASum = ProbSN + ProbRA + ProbPL
            #NonProbPLSum = ProbSN + ProbFZRA + ProbRA

            #RAmax = np.where(ProbRA > NonProbRASum, np.where(TP>0.001, 100, 0),0)
            #SNmax = np.where(ProbSN > NonProbSNSum, np.where(TP>0.001, 200, 0),0)
            FZRAmax = xr.where(ProbFZRA >= 2*NonProbFZRASum, TP, 0)
            #PLmax = np.where(ProbPL > NonProbPLSum, np.where(TP>0.001, 400, 0),0)

            #Sum = RAmax + SNmax + FZRAmax + PLmax

            #Mix = np.where(TP>0.001, np.where(Sum==0, 500, 0),0)

            return FZRAmax


       def executeDominantPLPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):

            NonProbPLSum = ProbSN + ProbFZRA + ProbRA

            PLmax = xr.where(ProbPL >= 2*NonProbPLSum, TP, 0)

            #Sum = RAmax + SNmax + FZRAmax + PLmax

            #Mix = np.where(TP>0.001, np.where(Sum==0, 500, 0),0)

            return PLmax

       def executeDominantFZRAPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbPL<=2*ProbFZRA) & (ProbFZRA<=2*ProbPL) & (ProbPL>=1.5*ProbSN) & (ProbFZRA>=1.5*ProbSN) & (ProbPL>=1.5*ProbRA) & (ProbFZRA>=1.5*ProbRA)

            #mask = (ProbPL>=50) & (ProbFZRA>=50) & (ProbSN<50) & (ProbRA<50)
            #NonProbPLSum = ProbSN + ProbFZRA + ProbRA
            FZRAPLMix = xr.where(mask, TP, 0)

            return FZRAPLMix

       def executeDominantSNPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbPL<=2*ProbSN) & (ProbSN<=2*ProbPL) & (ProbPL>=1.5*ProbFZRA) & (ProbSN>=1.5*ProbFZRA) & (ProbPL>=1.5*ProbRA) & (ProbSN>=1.5*ProbRA)            

           # mask = (ProbPL>=50) & (ProbSN>=50) & (ProbFZRA<50) & (ProbRA<50)
            SNPLMix = xr.where(mask, TP, 0)

            return SNPLMix

       def executeDominantSNFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbFZRA<=2*ProbSN) & (ProbSN<=2*ProbFZRA) & (ProbFZRA>=1.5*ProbPL) & (ProbSN>=1.5*ProbPL) & (ProbFZRA>=1.5*ProbRA) & (ProbSN>=1.5*ProbRA) 
        #    mask = (ProbFZRA>=50) & (ProbSN>=50) & (ProbPL<50) & (ProbRA<50)
            SNFZRAMix = xr.where(mask, TP, 0)

            return SNFZRAMix

       def executeDominantSNFZRAPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbFZRA<=2*ProbSN) & (ProbFZRA<=2*ProbPL) & (ProbSN<=2*ProbFZRA)  & (ProbSN<=2*ProbPL)  & (ProbPL<=2*ProbFZRA) & (ProbPL<=2*ProbSN) & (ProbFZRA>=1.5*ProbRA) & (ProbSN>=1.5*ProbRA) & (ProbPL>=1.5*ProbRA)          
          #  mask = (ProbRA == 0) & (ProbPL<=2.1*ProbSN) & (ProbPL<=2.1*ProbFZRA) & (ProbSN<=2.1*ProbPL) & (ProbSN<=2.1*ProbFZRA) & (ProbFZRA<=2.1*ProbPL) & (ProbFZRA<=2.1*ProbSN) 
         #   mask = (ProbFZRA>=50) & (ProbSN>=50) & (ProbPL>=50) & (ProbRA<50)
            SNFZRAPLMix = xr.where(mask, TP, 0)

            return SNFZRAPLMix

       def executeDominantRASNMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbRA<=2*ProbSN) & (ProbSN<=2*ProbRA) & (ProbRA>=1.5*ProbFZRA) & (ProbRA>=1.5*ProbPL) & (ProbSN>=1.5*ProbFZRA) & (ProbSN>=1.5*ProbPL)
           # mask = (ProbRA>=50) & (ProbSN>=50) & (ProbFZRA<50) & (ProbPL<50)
            RASNMix = xr.where(mask, TP, 0)

            return RASNMix

       def executeDominantRAPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbPL<=2*ProbRA) & (ProbRA<=2*ProbPL) & (ProbPL>=1.5*ProbFZRA) & (ProbRA>=1.5*ProbFZRA) & (ProbPL>=1.5*ProbSN) & (ProbRA>=1.5*ProbSN)   
           # mask = (ProbRA>=50) & (ProbPL>=50) & (ProbFZRA<50) & (ProbRA<50)
            RAPLMix = xr.where(mask, TP, 0)

            return RAPLMix

       def executeDominantRASNPLMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbRA<=2*ProbSN) & (ProbRA<=2*ProbPL) & (ProbSN<=2*ProbRA)  & (ProbSN<=2*ProbPL)  & (ProbPL<=2*ProbRA) & (ProbPL<=2*ProbSN) & (ProbRA>=1.5*ProbFZRA) & (ProbSN>=1.5*ProbFZRA) & (ProbPL>=1.5*ProbFZRA) 
           # mask = (ProbFZRA == 0) & (ProbPL<=2.1*ProbSN) & (ProbPL<=2.1*ProbRA) & (ProbSN<=2.1*ProbPL) & (ProbSN<=2.1*ProbRA) & (ProbRA<=2.1*ProbPL) & (ProbRA<=2.1*ProbSN) 
           # mask = (ProbRA>=50) & (ProbSN>=50) & (ProbPL>=50) & (ProbFZRA<50)
            RASNPLMix = xr.where(mask, TP, 0)

            return RASNPLMix

       def executeDominantRAFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbFZRA<=2*ProbRA) & (ProbRA<=2*ProbFZRA) & (ProbFZRA>=1.5*ProbPL) & (ProbRA>=1.5*ProbPL) & (ProbFZRA>=1.5*ProbSN) & (ProbRA>=1.5*ProbSN)   
           # mask = (ProbRA>=50) & (ProbPL>=50) & (ProbFZRA<50) & (ProbRA<50)
            RAFZRAMix = xr.where(mask, TP, 0)

            return RAFZRAMix

       def executeDominantRASNFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbRA<=2*ProbSN) & (ProbRA<=2*ProbFZRA) & (ProbSN<=2*ProbRA)  & (ProbSN<=2*ProbFZRA)  & (ProbFZRA<=2*ProbRA) & (ProbFZRA<=2*ProbSN) & (ProbRA>=1.5*ProbPL) & (ProbSN>=1.5*ProbPL) & (ProbPL>=1.5*ProbPL) 
           # mask = (ProbFZRA == 0) & (ProbPL<=2.1*ProbSN) & (ProbPL<=2.1*ProbRA) & (ProbSN<=2.1*ProbPL) & (ProbSN<=2.1*ProbRA) & (ProbRA<=2.1*ProbPL) & (ProbRA<=2.1*ProbSN) 
           # mask = (ProbRA>=50) & (ProbSN>=50) & (ProbPL>=50) & (ProbFZRA<50)
            RASNFZRAMix = xr.where(mask, TP, 0)

            return RASNFZRAMix


       def executeDominantRAPLFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbRA<=2*ProbFZRA) & (ProbRA<=2*ProbPL) & (ProbFZRA<=2*ProbRA)  & (ProbFZRA<=2*ProbPL)  & (ProbPL<=2*ProbRA) & (ProbPL<=2*ProbFZRA) & (ProbRA>=1.5*ProbSN) & (ProbFZRA>=1.5*ProbSN) & (ProbPL>=1.5*ProbSN) 
           # mask = (ProbFZRA == 0) & (ProbPL<=2.1*ProbSN) & (ProbPL<=2.1*ProbRA) & (ProbSN<=2.1*ProbPL) & (ProbSN<=2.1*ProbRA) & (ProbRA<=2.1*ProbPL) & (ProbRA<=2.1*ProbSN) 
           # mask = (ProbRA>=50) & (ProbSN>=50) & (ProbPL>=50) & (ProbFZRA<50)
            RAPLFZRAMix = xr.where(mask, TP, 0)

            return RAPLFZRAMix


       def executeDominantRASNPLFZRAMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):
            mask = (ProbRA<=2*ProbFZRA) & (ProbRA<=2*ProbPL) & (ProbRA<=2*ProbSN) & (ProbFZRA<=2*ProbRA)  & (ProbFZRA<=2*ProbPL)  & (ProbFZRA<=2*ProbSN)  & (ProbPL<=2*ProbRA) & (ProbPL<=2*ProbFZRA) & (ProbPL<=2*ProbSN) & (ProbSN<=2*ProbRA) & (ProbSN<=2*ProbFZRA) & (ProbSN<=2*ProbPL) 
           # mask = (ProbFZRA == 0) & (ProbPL<=2.1*ProbSN) & (ProbPL<=2.1*ProbRA) & (ProbSN<=2.1*ProbPL) & (ProbSN<=2.1*ProbRA) & (ProbRA<=2.1*ProbPL) & (ProbRA<=2.1*ProbSN) 
           # mask = (ProbRA>=50) & (ProbSN>=50) & (ProbPL>=50) & (ProbFZRA<50)
            RASNPLFZRAMix = xr.where(mask, TP, 0)

            return RASNPLFZRAMix

       

       def executeDominantMixPtype(ProbSN, ProbRA, ProbFZRA, ProbPL, TP):

            NonProbRASum = ProbSN + ProbFZRA + ProbPL
            NonProbSNSum = ProbRA + ProbFZRA + ProbPL
            NonProbFZRASum = ProbSN + ProbRA + ProbPL
            NonProbPLSum = ProbSN + ProbFZRA + ProbRA

            RAmax = xr.where(ProbRA > 2*NonProbRASum, np.where(TP>0.001, 100, 0),0)
            SNmax = xr.where(ProbSN > 2*NonProbSNSum, np.where(TP>0.001, 200, 0),0)
            FZRAmax = xr.where(ProbFZRA > 2*NonProbFZRASum, np.where(TP>0.001, 300, 0),0)
            PLmax = xr.where(ProbPL > 2*NonProbPLSum, np.where(TP>0.001, 400, 0),0)

            Sum = RAmax + SNmax + FZRAmax + PLmax

            #Mix = np.where(TP>0.001, np.where(Sum==0, 500, 0),0)
            Mix = xr.where(Sum==0, TP, 0)

            return Mix






