import numpy as np
import xarray as xr

class ProbIceStuff:
        def rhWaterToIce(rhWaterGrid, temps):

            #"""rhWaterToIce - Converts relative humidity with respect to water to one with respect to
            #ice.
     
            #Args:
            #    ndarray rhWaterGrid: relative humidity with respect to water (% * 100)
            #    ndarray temp: air temperature (degrees Celsius)
            #Returns:
            #    ndarray of relative humidity with respect to ice (% * 100)
            #"""
    
            # Convert air temperature into Kelvin
            tempInK = temps + 273.15
    
            # Get the natural logarithm of this temperature
            naturalLogTemp = np.log(tempInK)
    
            # Compute the vapor pressure with respect to water
            vaporPressureWRTwater = np.exp(53.67957 - (6743.769 / tempInK) - (4.8451 * naturalLogTemp))
    
            # Compute the saturation vapor pressure with respect to ice
            satVaporPressureWRTice = np.exp(23.33086 - (6111.72784 / tempInK) + (0.15215 * naturalLogTemp))
    
            # Convert the relative humidity with respect to water to one with respect to ice
            rhIceGrid = rhWaterGrid * vaporPressureWRTwater / satVaporPressureWRTice
    
            # Return the completed grid
            return rhIceGrid


        def probIceForTemp(temp):
           # """probIceForTemp - Approximates the probability of active ice nuclei.
    
            #Args:
             #   integer temp: absolute value of temperature in snow growth region (degrees C)
    
            #Returns:
            #    integer probability of active ice nuclei (% * 100)
            #"""
    
            # Approximate probability from absolute value of temperature
        #    if temp == 5:
       #         prob = 0           
      #      elif temp == 6:
     #           prob = 0            
      #      elif temp == 7:
       #         prob = 1#1         
            if temp == 8:
                prob = 30
            elif temp == 9:
                prob = 50#42
            elif temp == 10:
                prob = 65#51
            elif temp == 11:
                prob = 85#65
            elif temp == 12:
                prob = 92#78
            elif temp == 13:
                prob = 100#85
            elif temp == 14:
                prob = 100#95
            elif temp == 15:
                prob = 100
    
            # Return the probability
            return prob



        def BI_calcMaxTAloft(tmp_c, height, topo, meters):
            #"""BI_calcMaxTAloft - Calculates the maximum temperature vertically within the full model
            #cube. Max temperature is either from the warm nose or from a height at least 2,000 ft AGL.

            #Args:
            #ndarray t_c: model cube of temperature (K)
            #ndarray gh_c: model cube of geopotential height (m MSL)
            #ndarray topo: elevation of actual surface topography (m MSL)

            #Returns:
            #float32 ndarray MaxTaloft: maximum temperature aloft (degrees C)
            #float32 ndarray self.HeightMaxTAloft: height of maximum temperature aloft (m MSL)
            #"""

            # Use the full model cube (both isobaric and boundary layer levels), if we can
            #    try:
            #       BLH = self.BI_BLH
            #      BLT = self.BI_BLT
            #  except BaseException:

            BLH = height
            BLT = tmp_c

            # Initialize some values and masks
            MaxTaloft = 0
            HeightMaxTAloft = 0

            # Identify areas which are AGL, and 2,000 ft (609.6 m) AGL
            maskAboveGround = (BLH - topo) > 0
            mask2kFTAboveGround = (BLH - topo) >= meters#609.6

            # Look through the cube up to the highest level we need
            


            for i in range(1, len(BLT)):

                # Identify areas where a new max temperature aloft is needed
                useData = BLT[i] > MaxTaloft

                # If there are any temperatures which may change
                if useData.any():

                    # Compute the lapse rate for the layer beneath this level
                    lapseRate = BLT[i] - BLT[i - 1]

                    # Identify temperatures to use from this level. Either an inverted layer AGL,
                    # or at least 2 kft AGL
                    useData &= ((lapseRate > 0) & maskAboveGround[i]) | mask2kFTAboveGround[i]

                    # Update the maximum temperature aloft and its height
                    MaxTaloft = xr.where(useData, BLT[i], MaxTaloft)
                    HeightMaxTAloft = xr.where(useData, BLH[i], HeightMaxTAloft)

            # Convert this grid to degrees Celsius
            #MaxTaloft[MaxTaloft > 100] -= 273.15
            MaxTaloft = xr.where(MaxTaloft>100, MaxTaloft -273.15, MaxTaloft) 

            # Smooth this grid a little, before we return it
            # MaxTaloft = self.BI_smoothpm(MaxTaloft, 3)

            # Return the completed grid
            return MaxTaloft
