#!/usr/bin/env python

import numpy as np
from pathlib import Path
from numpy import *
import numpy
import sys
import matplotlib.pyplot as plt
import matplotlib.colors as col
import matplotlib.cm as cm
from MBG_Ptypes import MBG_Ptypes
from ProbIceStuffForSoundings import ProbIceStuffForSoundings
#*******SETTING CONSTANTS*************************
def ExecuteEnergiesProbIce(PPA,H,DTK,TK,RH,periods,ID,TIME):
  flev=0
  flevL=0

  #*****REVERSING ORDER OF ARRAYS TO INTEGRATE FROM TOP DOWNWARD*********
  H[:]=H[::-1]
  PPA[:]=PPA[::-1]
  RH[:]=RH[::-1]
  TK[:]=TK[::-1]
  DTK[:]=DTK[::-1]

  #*******CALCULATING WETBULB TEMPERATURE AND HEIGHT INTERVALS**********
  TW=[] #wetbulb temperature
  AveTW=[] #Average Layer TW
  AveT=[]
  PEnergy=[] #Layer +Enegy J/KG
  NEnergy=[] #Layer -Enegy J/KG
  TotalPEnergy=[]
  TotalNEnergy=[]
#  ProbIce=0
  RHice=[]
  bottomGH=0.0
  totalAllowedLayers = 0
  totalAllowedLayers2 = 0
  
  dh=[] #depth of vertical layers
  RHAve=[]
 # print(RH)
  for K in range(len(TK)):
    
    H[K]=H[K]-H[len(TK)-1]
    L=2.5e6
    es=611*exp(L/461.5*(1/273.16-1/TK[K]))
    zlcl=125*(TK[K]-DTK[K])
    tlcl=TK[K]-9.8/1000*zlcl
    rs=0.622*es/(PPA[K]-es)
    Gs=9.8065/1004.7*(1+rs*L/287.0/TK[K])/(1+L**2*rs*0.622/1004.7/287/TK[K]**2)
    TW.append(float(tlcl+Gs*zlcl))

  ####Find RH with respect to ice################################################
    naturalLogTemp = numpy.log(TK[K])
    #  Compute the vapor pressure with respect to water
    vaporPressureWRTwater = numpy.exp(53.67957 - (6743.769 / TK[K]) - (4.8451 * naturalLogTemp))
    #  Compute the saturation vapor pressure with respect to ice
    satVaporPressureWRTice = numpy.exp(
       23.33086 - (6111.72784 / TK[K]) + (0.15215 * naturalLogTemp))
    #  Convert the relative humidity with respect to water to one with respect to ice
    RHice.append(float( RH[K] * vaporPressureWRTwater / satVaporPressureWRTice))

  ####HEight of highest FZ Level.
    if TW[0]>=273.15:
      flev=0
    elif TW[K]>=273.15 and TW[K-1]>=273.15 and flev==0:
      flev=K  

  #####Height of lowest FZ Levl.
    if TW[0]>=273.15:
      flevL=0
    elif TW[K]<=273.15 and TW[K-1]>=273.15:
      flevL=K
  ###########################################################################
    if flevL>0 and flev==0:
      flev=flevL
    
  ###############################################################################


  ################    
    
    if K==0:
      dh.append(0)
      AveT.append(0)
      AveTW.append(0)
      PEnergy.append(0)
      NEnergy.append(0)

    else:
      dh.append(H[K-1]-H[K])
      AveT.append((TK[K-1]+TK[K])/2)
      AveTW.append((TW[K-1]+TW[K])/2)
      PEnergy.append(9.81*dh[K]*((AveTW[K]-273.15)/273.15))
      NEnergy.append(9.81*dh[K]*((AveTW[K]-273.15)/273.15))    
      if PEnergy[K] < 0:
        PEnergy[K] =0
  ###make sure to add a small amount of PE for cases when the max TW goes above
   ###freezing at at least 1 level.
      if K <28 and TW[K]>=273.15 and TotalPEnergy ==0:
        PEnergy[K]=0.1             
     
      if NEnergy[K] > 0 or flev ==0:    
        NEnergy[K] =0

    if PEnergy[K] >= 0:
      TotalPEnergy = sum(PEnergy)      
  ####since small warm layers aloft can lead to the positive energy computing to 0,
   ###make sure to add a small amount of PE for cases when the max TW goes above
   ###freezing at at least 1 level.       
    if flev>0 and TotalPEnergy>=0 and TotalPEnergy<0.1:
      TotalPEnergy=0.1
      
     
    if NEnergy[K] <= 0:
      TotalNEnergy = sum(NEnergy)    
    else:
      TotalNEnergy = 0
    
  #####PROBICE section begins ##########
      
  ########Start scanning to find the first potential moist precipiation layer
  ########for ProbIce Calculation

   ######Reverse data back from bottom to top for probIce Scaning. 
  dh[:]=dh[::-1]
  H[:]=H[::-1]
  PPA[:]=PPA[::-1]
  RH[:]=RH[::-1]
  TK[:]=TK[::-1]
  DTK[:]=DTK[::-1]
  RHice[:]=RHice[::-1]
 # ProbIce[:]=ProbIce[::-1]
  TW[:]=TW[::-1]
  RHAve[:]=RHAve[::-1]

  ###############################################################################################################################
  # Calculate ProbIce Present
  ##############################################################################################################################

  temperatureListAboveZero = [8, 9, 10, 11, 12, 13, 14, 15]
   # initialize the rhGrid array
  rhGrid = []
  for i in [0, 1, 2, 3, 4, 5, 6, 7]:
         rhGrid.append(0)
  for i in temperatureListAboveZero:
         rhGrid.append(0)
       
   # pre-scan to determine maximum height level where ice in cloud is present
   # i.e. this method purpose is to prevent ice in clouds above a 1500+ meter thick of dry air
   # (rh <75%) from entering lower clouds
  H2=H[::-1]
  allowableMaxGH = H[len(H)-1]  #H2[1]           
  #print(H)
  bottomGHrhDry = RH[1] < 75
  
   # Added code for checking if bottom 1 km has mean RH of 85% or higher
   #totalAllowedLayers = 0
   #totalAllowedLayers2 = 0
  layerRH = 0
  layertemp = 0
  layerheight = 0
  ProbIcePresent = 0

   ##############
  for i in range(len(H)-1):    

         currentLevelGH = H[i]
         
         currentLevelGHrhDry = RH[i] < 75
         if i > 1:
             previousLevelGHrhDry = RH[i - 1] < 75
             currentLevelGHrhDry = currentLevelGHrhDry | previousLevelGHrhDry
         if i > 2:
             currentLevelGHrhDry = (currentLevelGHrhDry | previousLevelGHrhDry | (RH[i - 2] < 75))

         Mask = (currentLevelGHrhDry & bottomGHrhDry & ((currentLevelGH - bottomGH) > 1500) & (bottomGH < allowableMaxGH))

       #  allowableMaxGH[Mask] = bottomGH[Mask]
         allowableMaxGH = np.where(Mask, bottomGH, allowableMaxGH)
 
         bottomGH = np.where(currentLevelGHrhDry == False, currentLevelGH, bottomGH)   

         Mask = bottomGH > 0
         bottomGHrhDry = np.where(Mask, currentLevelGHrhDry, bottomGHrhDry)

         # Added code to use later which checks to see if bottom 1 km has a mean RH of 85% or
         # higher.  Basically for ProbIcePresent to diagnose drizzle / freezing drizzle situation
         diffHeightTopo = H[i] - H[0]
         mask = (diffHeightTopo > 0) & (diffHeightTopo <= 1500) 
         totalAllowedLayers = np.where(mask, totalAllowedLayers + 1, totalAllowedLayers)
         layerRH  = np.where(mask, (layerRH + RH[i]), layerRH)                
                  
         mask2 = (diffHeightTopo > 0) & (diffHeightTopo <= 1500) & (RH[i] > 90)
         totalAllowedLayers2 = np.where(mask2, totalAllowedLayers2 + 1, totalAllowedLayers2)
                   
         #      mask2 = (diffHeightTopo >= 900) & (diffHeightTopo <= 1200)    
         #     totalAllowedLayers2[mask2] += 1           
         #    layertemp[mask2] = (layertemp + tempCube[i])[mask2]#/(layerheight - ghCube[i])[mask]
         #########################        
                      
   # get the ProbIce for each temperature
  for requestedTemp in temperatureListAboveZero: 
         prevRH = 0
         prevTemp = 0
         # scan the cube for the relative humidity at the requested temperature
         # below the height found in previous section, stored as allowableMaxGH.
         for i in range(len(TK)- 1):
             maskAboveGround = H[i] > H[0]
             temp = TK[i] - 273.15  # Convert to C

             prevMaskAboveGround = H[i - 1] > H[0]
             MaskHeightBelowMax = H[i] <= allowableMaxGH
             if not np.array_equal(prevRH, 0):
                 # linear interpolate to determine the RH at temperature

                 slope = (RH[i] - prevRH) / (temp+0.01 - prevTemp)
                 intercept = RH[i] - slope * temp
                 rhRequestedTemp = slope * requestedTemp * -1 + intercept

                 MaskStayingAboveGround = maskAboveGround & prevMaskAboveGround
                 MaskRHHigher = rhRequestedTemp > rhGrid[requestedTemp]          

                 Mask = (MaskHeightBelowMax & MaskStayingAboveGround & (prevTemp < requestedTemp * -1) & (temp > requestedTemp * -1) & MaskRHHigher)
                 
                 rhGrid[requestedTemp] = np.where(Mask, rhRequestedTemp, rhGrid[requestedTemp])                

                 Mask = (MaskHeightBelowMax & MaskStayingAboveGround & (prevTemp > requestedTemp * -1) & (temp < requestedTemp * -1) & MaskRHHigher)

                 rhGrid[requestedTemp] = np.where(Mask, rhRequestedTemp, rhGrid[requestedTemp])

             else:
                 Mask = (MaskHeightBelowMax & maskAboveGround & (temp == requestedTemp * -1) & (RH[i] > rhGrid[requestedTemp]))
                 rhGrid[requestedTemp] = np.where(Mask, RH[i], rhGrid[requestedTemp])

             prevTemp = temp
             prevRH = RH[i]

         # Change rhGrid from w.r.t. water to w.r.t. ice

         rhGrid[requestedTemp] = ProbIceStuffForSoundings.rhWaterToIce(rhGrid[requestedTemp], requestedTemp * -1)

         # Create the probability of Ice for the requestedTemp

         probIceForTemp = (rhGrid[requestedTemp] / 100 * ProbIceStuffForSoundings.probIceForTemp(requestedTemp) / 100)* 100
                            
         # Ensure the probability of ice present is greater than or equal to the
         # probability of Ice for this requested Temp
         Mask = probIceForTemp > ProbIcePresent
         ProbIcePresent = np.where(Mask, probIceForTemp, ProbIcePresent)
       #  ProbIcePresent = round(ProbIcePresent,1)
               
#  MaxTAloft = ProbIceStuffForSoundings.BI_calcMaxTAloft(TK, H, H[0])
   #  MaxTAloft = self.getGrids(model, "MaxTAloft", sfcPLevel, tr, noDataError=0)   
   # apply the MaxTAloft to assign 100 to ProbIcePresent if temperatures are colder than -14C
#  ProbIcePresent[MaxTAloft < -14] = 100
       
   # Added code which checks to see if bottom 1 km has mean RH of 85% RH or higher.
   # Basically for ProbIcePresent to diagnose drizzle / freezing drizzle situation ###
  mask = layerRH / totalAllowedLayers < 85
  ProbIcePresent[mask] = 100
               
#  mask2 = (totalAllowedLayers2) / (totalAllowedLayers) <= 0.6#& twsurf<=273.15 
                          
#  ProbIcePresent[mask2] = 100.0           
   ####################################################
   # minValue = 0.0
   #  maxValue = 100.0
   #   ProbIcePresent.clip(minValue, maxValue, ProbIcePresent)
   # Smooth the Probability of Ice Present grid
   #ProbIcePresent = self.BI_smoothpm(ProbIcePresent, 6)
   #return ProbIcePresent
  minValue = 0
  maxValue = 100
  ProbIcePresent.clip(minValue, maxValue, ProbIcePresent)        
  ProbIce = ProbIcePresent
  ProbIce = np.round(ProbIce)
  #print("RH",RH)
  ####################Print out the final data##################################
#  print("ProbIce", ProbIce,"%")
#  print("Melting Energy-->",round(TotalPEnergy,1),"J/KG") 
#  print("Refreezing Energy-->",round(TotalNEnergy,1),"J/KG")

  TotalNEnergy=-TotalNEnergy
  return ProbIce, TotalPEnergy, TotalNEnergy, PPA, TK, DTK, H, TW, TIME

  
def ExecutePtypes(ProbIceAve, TotalPEnergy2, TotalNEnergy2, PPA2, H2,DTK2,TK2,TW2,t,ID,TIME2, Precip, WindSpeed, sitenamea, siteb, lastperiod, TotalPrecip, TotalFZRA_amounts, TotalSN_amounts, TotalPL_amounts):  
  ###Precipitation type identification
  ###ProbFRZRA/RA
 # if lastperiod == 84:
  #   i=t
  #else:
  #   i=t+3
  PPA = PPA2
  H = H2
  DTK = DTK2
  TK = TK2
  TW = TW2
  TIME = TIME2
  i=t
  SFCTF = (TK[0] - 273.15) * 9/5 + 32
  SFCTWF = (TW[0] - 273.15) * 9/5 + 32  
    
  TotalPEnergy = TotalPEnergy2
  TotalNEnergy = TotalNEnergy2 
  ProbIce = ProbIceAve
  ProbIceText = np.round(ProbIce)
  ProbIceText2 =str(int(round(ProbIceText)))
###############################################
### Set 0 values to - for text output
  if TotalPEnergy ==0:
    TotalPEnergyText = "-"
  else:
    TotalPEnergyText =str(int(round(TotalPEnergy)))

  if TotalNEnergy ==0:
    TotalNEnergyText = "-"
  else:
    TotalNEnergyText =str(int(round(TotalNEnergy)))

    
######################################################
  #Initally set all Probs to 0  
  ProbRA = 0
  ProbFZRA = 0
  ProbSN = 0
  ProbPL = 0

  ProbLQi=(-2.1*TotalNEnergy)+(0.2*TotalPEnergy)+458
  if ProbLQi>100:
    ProbLQi=100
  if ProbLQi<0:
    ProbLQi=0
  if TotalPEnergy<5:
    ProbLQi=ProbLQi*(0.2*TotalPEnergy)
   
  ProbLQ=(100-ProbIce)+(ProbIce/100)*ProbLQi
  if ProbLQ>100:
    ProbLQ=100
  if ProbLQ<0:
    ProbLQ=0

  if SFCTWF>=30 and SFCTF>32:
    ProbRA=ProbLQ
  if SFCTF>=34:
    ProbRA= ProbLQ

  ThirdPotLQ = ProbLQ/3
  if SFCTWF <=32 and SFCTF <=34:
    ProbFZRA = ThirdPotLQ
  if SFCTWF <=32 and SFCTF<=33:
    ProbFZRA = ProbLQ
  if SFCTF >= 35:
    ProbFZRA = 0
    
#  if TW[0]>273.1:
#    ProbRA=ProbFZRA
#    ProbFZRA=0
#  else:
#    ProbRA=0
#    ProbFZRA=ProbFZRA

#  print("DFDF",TK, TW) 
  #print("ProbFZRA-->",np.round(ProbFZRA,1),"%")
  #print("ProbRA-->",np.round(ProbRA,1),"%")

  ###ProbSN
  ProbSNi=1540*exp(-0.29*TotalPEnergy)
  if ProbSNi>100:
    ProbSNi=100
  if ProbSNi<0:
    ProbSNi=0
  ProbSN=(ProbIce/100)*ProbSNi
  if ProbSN>100:
    ProbSN=100
  if ProbSN<0:
    ProbSN=0

  #print("ProbSN-->",round(ProbSN,1),"%")
  ####ProbPL
  ProbPLi=(2.3*TotalNEnergy)-(42*log(TotalPEnergy+1))+3
  #print(ProbPLi)
  if ProbPLi>100:
    ProbPLi=100
  if ProbPLi<0:
    ProbPLi=0
  ProbPL=(ProbIce/100)*ProbPLi
  if ProbPL>100:
    ProbPL=100
  if ProbPL<0:
    ProbPL=0
  if TotalPEnergy<0.1:
    ProbPL=0
  if TW[0]>276.1:
    ProbPL=0    
#  print("ProbPL-->",round(ProbPL,1),"%")
  SFCTw = TW[0]
  #convert to Fahrenheit for tables
  SFCTw2 = (SFCTw - 273.15) * 9/5 +32

  # Dominant P-TYPE
  AllProbs = ProbRA + ProbFZRA + ProbSN + ProbPL
  maxProb = __builtins__['max'](ProbRA, ProbFZRA, ProbSN, ProbPL)
  PrecipPlot = Precip[0]

  if AllProbs <= 0 or maxProb <= 0:
    MainPtype = "None"
  else:
    # 1. Check for a clear single dominant type (>= 75% of total probability)
    if ProbRA == maxProb and ProbRA >= 0.75 * AllProbs:
      MainPtype = "DZ" if (ProbIce < 50 and PrecipPlot <= 0.01) else "RA"
    elif ProbFZRA == maxProb and ProbFZRA >= 0.75 * AllProbs:
      MainPtype = "FZDZ" if (ProbIce < 50 and PrecipPlot <= 0.01) else "FZ"
    elif ProbSN == maxProb and ProbSN >= 0.75 * AllProbs:
      MainPtype = "SN"
    elif ProbPL == maxProb and ProbPL >= 0.75 * AllProbs:
      MainPtype = "PL"

    # 2. Otherwise, collect all types that are at least half of maxProb
    else:
      halfMax = maxProb / 2.0
      hasRA   = ProbRA >= halfMax
      hasFZ   = ProbFZRA >= halfMax
      hasSN   = ProbSN >= halfMax
      hasPL   = ProbPL >= halfMax

      # If RA and FZRA are both >= halfMax alongside SN/PL, keep the stronger liquid type
      # so it maps cleanly to your existing 3-way codes (RASNPL or FZSNPL)
      if hasRA and hasFZ and (hasSN or hasPL):
        if ProbFZRA >= ProbRA:
          hasRA = False
        else:
          hasFZ = False

      # 3-way mixes
      if hasRA and hasSN and hasPL:
        MainPtype = "RASNPL"
      elif hasFZ and hasSN and hasPL:
        MainPtype = "FZSNPL"

      # 2-way mixes
      elif hasSN and hasPL:
        MainPtype = "SNPL"
      elif hasFZ and hasSN:
        MainPtype = "FZSN"
      elif hasRA and hasSN:
        MainPtype = "RASN"
      elif hasRA and hasPL:
        MainPtype = "RAPL"
      elif hasFZ and hasPL:
        MainPtype = "FZPL"
      elif hasRA and hasFZ:
        MainPtype = "RA&FZ"

      # 3. Fallback for the 50%-75% dead zone (only 1 type is >= halfMax, e.g. 70% SN / 30% RA)
      elif ProbRA == maxProb:
        MainPtype = "DZ" if (ProbIce < 50 and PrecipPlot <= 0.01) else "RA"
      elif ProbFZRA == maxProb:
        MainPtype = "FZDZ" if (ProbIce < 50 and PrecipPlot <= 0.01) else "FZ"
      elif ProbSN == maxProb:
        MainPtype = "SN"
      else:
        MainPtype = "PL"
  
      
  FZRA_amounts = MBG_Ptypes.executeFZRAAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, Precip, WindSpeed, SFCTw)
  PL_amounts = MBG_Ptypes.executePLAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, Precip)
  SN_amounts = MBG_Ptypes.executeSNAmounts(ProbSN, ProbRA, ProbFZRA, ProbPL, Precip, SFCTw)
 # print("precip",Precip)
  #print("Precip0",Precip[0])
  Precip = Precip[0]
  FZRA_amounts = FZRA_amounts[0]
  SN_amounts = SN_amounts[0]
  PL_amounts = PL_amounts[0]

  if Precip <0.001:
   MainPtype = ""#"NP"  

  if i==0:
     TotalPrecip == 0#Precip
     TotalFZRA_amounts ==0# FZRA_amounts
     TotalSN_amounts == 0#SN_amounts
     TotalPL_amounts ==0# PL_amounts
  else:
     TotalPrecip = Precip + TotalPrecip
     TotalFZRA_amounts = FZRA_amounts + TotalFZRA_amounts
     TotalSN_amounts = SN_amounts + TotalSN_amounts
     TotalPL_amounts = PL_amounts + TotalPL_amounts

###############################################
### Set 0 values to - for text output
  if ProbRA ==0:
    ProbRAText = "-"
  else:
    ProbRAText = str(int(round(ProbRA))) 

  if ProbSN ==0:
    ProbSNText = "-"
  else:
    ProbSNText = str(int(round(ProbSN)))
    
  if ProbFZRA ==0:
    ProbFZRAText = "-"
  else:
    ProbFZRAText = str(int(round(ProbFZRA)))
    
  if ProbPL ==0:
    ProbPLText = "-"
  else:
    ProbPLText = str(int(round(ProbPL)))

  if Precip <0:
    Precip = 0
  else:
    Precip = Precip       

  if FZRA_amounts <=0:
    FZRA_amountsText = "-"
  else:
    FZRA_amountsText = round(FZRA_amounts, 2)

  if SN_amounts <=0:
    SN_amountsText = "-"
  else:
    SN_amountsText = round(SN_amounts,1)
    
  if PL_amounts <=0:
    PL_amountsText = "-"
  else:
    PL_amountsText = round(PL_amounts,1)

  if TotalFZRA_amounts ==0:
    TotalFZRA_amountsText = "-"
  else:
    TotalFZRA_amountsText = round(TotalFZRA_amounts,2)

  if TotalSN_amounts ==0:
    TotalSN_amountsText = "-"
  else:
    TotalSN_amountsText = round(TotalSN_amounts,1)
    
  if TotalPL_amounts ==0:
    TotalPL_amountsText = "-"
  else:
    TotalPL_amountsText = round(TotalPL_amounts,1)       
    
######################################################
###############################################################
###END
# Write file
# Perform a simple calculation
  if sitenamea == "p#b":
    sitename = "pb"
  else:
    sitename =sitenamea
# Store the calculated data as a string
#data_to_write = f"The difference between 1 and 2 is {TotalPEnergy}\n"
  from pathlib import Path
  out_dir = Path(__file__).resolve().parent.parent / "public" / "OutputTextFiles"
  out_dir.mkdir(parents=True, exist_ok=True)
  filename = str(out_dir / f"{siteb}{sitename}.txt")

# Store the calculated data in a list of strings
  header_linesTop = [
    f"{sitename}\n"
   # f"{TIME}\n",
    ]

  header_lines = [
    ["FCST Time", "|", "SFTW", "|", "ME", "RE", "PICE", "|", "P-RA", "P-FZ", "P-SN", "P-PL", "|", "PTyp", "|","QPF", "|", "SN_Amt", "FZ_Amt", "PL_Amt", "|", "TQPF", "|", "TSN", "TFZ", "TPL"]
    ]
  
  calculated_lines = [
    [*TIME, "|", round(SFCTw2,1), "|", TotalPEnergyText, TotalNEnergyText, ProbIceText2, "|", ProbRAText, ProbFZRAText, ProbSNText,ProbPLText, "|", MainPtype, "|", np.round(Precip,2), "|", SN_amountsText, FZRA_amountsText, PL_amountsText, "|", np.round(TotalPrecip,2), "|", TotalSN_amountsText, TotalFZRA_amountsText, TotalPL_amountsText]
    ]

# Attempt to open a *new* text file in exclusive creation mode ("x")
# This will only succeed if 'exclusive_data.txt' does not already exist.
  widths = [11,1,4,1,3,3,4,1,4,4,4,4,1,4,1,4,1,6,6,6,1,4,1,5,5,5]

  if i == 0:
    with open(filename, "w") as f:
 
   # with open("M:/Birk/PoWTStuff/MBGcode/Operational_Files/Bufkit_version/OutputTextFiles/GFS' + 'f{sitenamea}.txt", "w") as f:
        # Write the calculated data to the file
      f.writelines(header_linesTop)
    append_centered_data(filename, header_lines, widths)
    append_centered_data(filename, calculated_lines, widths)
 #   append_centered_data("M:/Birk/PoWTStuff/MBGcode/Operational_Files/Bufkit_version/OutputTextFiles/GFSord.txt", header_lines, widths) 
 #   append_centered_data("M:/Birk/PoWTStuff/MBGcode/Operational_Files/Bufkit_version/OutputTextFiles/GFSord.txt", calculated_lines, widths)
  else:
    append_centered_data(filename, calculated_lines, widths)

  if i == lastperiod:
    add_blank_lines(filename, filename + "final.txt")

   # append_centered_data("M:/Birk/PoWTStuff/MBGcode/Operational_Files/Bufkit_version/OutputTextFiles/GFSord.txt", calculated_lines, widths)

   # with open("M:/Birk/PoWTStuff/MBGcode/Operational_Files/RAOB_version/test.txt", "a") as f:
        # Write the calculated data to the file
    #  f.writelines(calculated_lines)
#    print("Calculated data has been written to 'exclusive_data.txt'")



#  print("Creating Plots and Tables", i)

  ###############################################################
  ###END
  ####################################################
  #######################################
  #******PLOTTING OUTPUT*********
  #*****CONVERT FROM meters to kft********
#  H_kft=[3.28084*i/1000.0 for i in H] 

  #******CONVERT TO DEGREES C*****
#  TW_C=[i-273.15 for i in TW]
#  TK_C=[i-273.15 for i in TK]
#  DTK_C=[i-273.15 for i in DTK]
#  plt.subplot(1,1,1)
#  plt.plot(TW_C,H_kft,'b',linewidth=2)
#  plt.plot(TK_C,H_kft,'r',linewidth=2)
#  plt.plot(DTK_C,H_kft,'g',linewidth=2)
#  t0=[0,0]
#  h0=[0,16.4042]
#  plt.plot(t0,h0,'k--')
#  t10=[-10,-10]
#  t15=[-15,-15]
#  plt.plot(t10,h0,'m--')
#  plt.plot(t15,h0,'m--')

#  plt.xlabel("T (C)")
#  plt.ylabel("Altitude ASL (kft)")
#  plt.xticks(arange(-30,90,3))
#  plt.grid(True)

#  plt.axis([-30,20,0,16.4042])

#  plt.figtext(0.78, 0.92,((sitenamea),(i), 'Date and Time', (TIME)), ha="right", fontsize=10, bbox={"facecolor":"orange", "alpha":0.5, "pad":5})
 
#  plt.figtext(0.4, 0.027,('ME', round(TotalPEnergy,1),'RE', round(-TotalNEnergy,1),'ProbIce', np.round(ProbIce)), ha="right", fontsize=8, bbox={"facecolor":"orange", "alpha":0.5, "pad":5})
#  plt.figtext(0.56, 0.027,('PoTFZ', round(ProbFZRA),'PoTR', round(ProbRA),'PoTS', round(ProbSN),'PoTPL', round(ProbPL)), ha="left", fontsize=8, bbox={"facecolor":"gray", "alpha":0.5, "pad":5}) # plt.show() # plt.show() # plt.show()
#  plt.figtext(0.68, 0.82,('QPF',np.round(Precip,2),np.round(TotalPrecip,2)), ha="left", fontsize=8, bbox={"facecolor":"gray", "alpha":0.5, "pad":5})
#  plt.figtext(0.68, 0.76,('SN',np.round(SN_amounts,2),np.round(TotalSN_amounts,2)), ha="left", fontsize=8, bbox={"facecolor":"blue", "alpha":0.5, "pad":5})
#  plt.figtext(0.68, 0.7,('FZ',np.round(FZRA_amounts,2),np.round(TotalFZRA_amounts,2)), ha="left", fontsize=8, bbox={"facecolor":"red", "alpha":0.5, "pad":5})
#  plt.figtext(0.68, 0.64,('PL',np.round(PL_amounts,2),np.round(TotalPL_amounts,2)), ha="left", fontsize=8, bbox={"facecolor":"purple", "alpha":0.5, "pad":5})
  
#  plt.savefig('M:/Birk/PoWTStuff/MBGcode/Operational_Files/Bufkit_version/OutputSoundings/IndividualSite/' + '{siteb}' + '{sitenamea}{i}.png'.format(siteb=siteb, sitenamea=sitenamea, i=i),format='png',bbox_inches=0,pad_inches=0,dpi=300)
#  plt.close()

  return TotalPrecip, TotalFZRA_amounts, TotalSN_amounts, TotalPL_amounts

def append_centered_data(filename, data_rows, column_widths):
    """
    Appends rows of data to a text file with columns centered.

    Args:
        filename (str): The name of the text file.
        data_rows (list of lists): A list where each inner list represents a row
                                   and contains the data for each column.
        column_widths (list of int): A list specifying the desired width for
                                     each column.
    """

    with open(filename, 'a') as f:
        for row in data_rows:
            formatted_row = []
            for i, item in enumerate(row):
                # Center the item within its specified column width
                formatted_item = f"{str(item):^{column_widths[i]}}"
                formatted_row.append(formatted_item)
            f.write(" ".join(formatted_row) + "\n")
            
  
def add_blank_lines(input_filename, output_filename, lines_per_block=4):
    """
    Reads an input text file and writes to an output file,
    inserting a blank line every 'lines_per_block' lines.

    Args:
        input_filename (str): The path to the input text file.
        output_filename (str): The path to the output text file.
        lines_per_block (int): The number of lines after which a blank line is inserted.
    """
    try:
        with open(input_filename, 'r') as infile:
            with open(output_filename, 'w') as outfile:
                line_count = -2
                for line in infile:
                    outfile.write(line)
                    line_count += 1
                    if line_count % lines_per_block == 0:
                        outfile.write('------------------------------------------------------------------------------------------------------------------------\n')  # Add a blank line
    except FileNotFoundError:
        print(f"Error: The file '{input_filename}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")


