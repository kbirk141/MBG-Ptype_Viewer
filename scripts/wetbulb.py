import numpy as np
import xarray as xr

class wetbulb:
	def WetBulb(temps, RH, level):
            pres = level
            minValue = 1.0
            maxValue = 100.0
            RH = xr.where(RH < 1, 1, RH)
            RH = xr.where(RH>100, 100, RH)
        #  Convert temperature from Kelvin to degrees Celsius
            tempsc = (temps - 273.15) 

            es = 6.11 * np.power(10, ((tempsc * 7.5) / (tempsc + 237.3)))
            a = (es * RH) / 611

            dewpointa = 237.3 * np.log(a)
        #dewpointb = (7.5 * np.log(10)) - np.log(a)
            dewpointb = (7.5*np.log(10)-np.log(a))
            Td = dewpointa / dewpointb

            ed = 6.11 * np.power(10, ((Td * 7.5) / (Td + 237.3)))

            Twc = ((((0.00066 * pres) * tempsc) + ((4098 * ed) / ((Td + 237.7)**2) * Td)) /
                ((0.0006 * pres) + (4098 * ed) / ((Td + 237.7)**2)))

            Tw = Twc + 273.15

            return Tw

