import numpy as np
import xarray as xr

class layerEnergy:
        def computeLayerEnergy(hghtUpper, hghtLower, twUpper, twLower):
            #  Compute the energy within this layer
            PE1 = (9.81 * ((hghtUpper - hghtLower) * (((twUpper + twLower) / 2) - 273.15) / 273.15))

            Mask = (PE1 < 0.1) & (twLower >= 273.15)
            PE = xr.where(Mask, 0.1, PE1)
             
            return PE#(9.81 * ((hghtUpper - hghtLower) * (((twUpper + twLower) / 2) - 273.15) / 273.15))


        def calcPositiveEnergy(subtotal, levelHeight, topo):

            #  Only count levels above desired height above ground level
            subtotal = xr.where(levelHeight <= topo, 0, subtotal)
            
            #subtotal[levelHeight <= topo] = 0

            #  Keep only positive portions of the layer
           # subtotal[subtotal < 0] = 0
            subtotal = xr.where(subtotal < 0, 0, subtotal)
            #  Return the subtotal for this layer

            return subtotal

        def calcNegativeEnergy(subtotal, levelHeight, topo):

            #  Only count levels above desired height above ground level
            #if aloft:
            #   subtotal[levelHeight <= topo + 600] = 0
            #else:
          #  subtotal[levelHeight <= topo] = 0
            subtotal = xr.where(levelHeight <= topo, 0, subtotal)
            #  Keep only negative portions of the layer
           # subtotal[subtotal > 0] = 0
            subtotal = xr.where(subtotal > 0, 0, subtotal)
            #print("subtotal after set", subtotal)

            #  Return the subtotal for this layer
            return subtotal
 
