import math

def get_density(T):
    """Returns the density in kg / m^3 at temperature T for 6061-T6 Aluminum"""
    #6061 - T6 Aluminum
    #Valid from T = 4 - 300K
    #Curve fit % error guess: 10

    #Reference:
    #Marquardt, E. D., Le, J. P., & Radebaugh, R. (2001). Cryogenic material properties database. In R. G. Ross Jr. (Ed.), Cryocoolers 11 (pp. 681–687). Kluwer Academic/Plenum Publishers. https://doi.org/10.1007/0-306-47112-4_84

    #Also: https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm

    a = -4.1272E+02
    b = -3.0640E-01
    c = 8.7960E-03
    d = -1.0055E-05
    e = 0

    rho293 = 2700 # kg / m^3
    L293 = math.cbrt(1 / rho293)
    L = L293 * (1 + (a + b * T + c * T * T + d * pow(T, 3) + e * pow(T, 4)) * pow(10, -5))   # (L-L293)/L293 = poly*1e-5
    density = 1 / pow(L, 3) # 1 kg per L^3 
    return density

def get_specific_heat(T):
    """Returns the specific heat in J / (kg K) at temperature T for 6061-T6 Aluminum"""
    #6061 - T6 Aluminum
    #Valid from T = 4 - 300 K
    #Curve fit % error relative to data: 5

    #Reference:
    #LNG Materials and Fluids. Ed. Douglas Mann
    #National Bureau of Standards, Cryogenics Division
    #First Edition, 1977. 

    #Also: https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm
    
    a = 46.6467
    b = -314.292
    c = 866.662
    d = -1298.3
    e = 1162.27
    f = -637.795
    g = 210.351
    h = -38.3094
    i = 2.96344

    return pow(10, a + b * (math.log10(T)) + c * pow(math.log10(T), 2) + d * pow(math.log10(T), 3) + e * pow(math.log10(T), 4) + f * pow(math.log10(T), 5) + g * pow(math.log10(T), 6) + h * pow(math.log10(T), 7) + i * pow(math.log10(T), 8))

def get_thermal_conductivity(T):
    """Returns the thermal conductivity in W / (m-K) at temperature T for 6061-T6 Aluminum"""
    a = 0.07918
    b = 1.0957
    c = -0.07277
    d = 0.08084
    e = 0.02803
    f = -0.09464
    g = 0.04179
    h = -0.00571
    i = 0

    return pow(10, a + b * (math.log10(T)) + c * pow(math.log10(T), 2) + d * pow(math.log10(T), 3) + e * pow(math.log10(T), 4) + f * pow(math.log10(T), 5) + g * pow(math.log10(T), 6) + h * pow(math.log10(T), 7) + i * pow(math.log10(T), 8))