import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

# defining variables and methods
# ALL UNITS IN KM, DAYS, KG
# STARTING FROM 1/3/2026

"""
NOTES FOR USER:
1. You can change the rocket parameters (mass, velocity, angle, inclination) to see how they affect the trajectory.
2. You can change the mission length and start date to see how they affect the trajectory.
3. The simulation assumes only gravitational forces from the Sun, Earth, and Mars.
4. The rocket's initial position is set to be 200 km away from Earth along the x-axis.
"""
G = 4.98233825*np.float_power(10, -10)  # gravitational constant in km^3/kg/day^2
AU = 149598023 
days = 160 # mission length in days
start_date = 0 # days from 1/3/2026 you want to start at 

earth_semimajor = 149598023
earth_eccentricity = 0.0167086
earth_period = 365.25 
earth_mass = 5.97219*np.float_power(10, 24)

moon_semimajor = 384748
moon_eccentricity = 0.0549006
moon_period = 27.55
moon_mass = 7.34767309*np.float_power(10,22)
moon_tilt = 5.145

mars_semimajor = 1.524 * AU
mars_eccentricity = 0.0934
mars_period = 687
mars_mass = 6.4171*np.float_power(10,23)
mars_tilt = 0.03228859116

sun_mass = 1.9885*np.float_power(10,30)

rocket_mass = 3000
rocket_velocity = 2482000
rocket_angle = -45  # angle from the x-axis in the xy-plane
rocket_inclination = 1  # angle from the xy-plane


def calculate_orbit_position(semimajor, eccentricity, period, days):
    """Calculate the position of a celestial body in its orbit."""
    mean_anomaly = 2 * np.pi * ((days + start_date) % period) / period
    eccentric_anomaly = mean_anomaly  # Initial guess

    # Solve Kepler's equation for eccentric anomaly
    for _ in range(10):
        eccentric_anomaly = mean_anomaly + eccentricity * np.sin(eccentric_anomaly)

    # Calculate true anomaly
    true_anomaly = 2 * np.arctan2(np.sqrt(1 + eccentricity) * np.sin(eccentric_anomaly / 2),
                                   np.sqrt(1 - eccentricity) * np.cos(eccentric_anomaly / 2))

    # Calculate distance from the focus
    if(semimajor == mars_semimajor):
        true_anomaly += 3.702507608 # value obtained by calculating where Mars is on 1/3/2026
    
    r = semimajor * (1 - eccentricity**2) / (1 + eccentricity * np.cos(true_anomaly))

    # Convert to Cartesian coordinates
    x = r * np.cos(true_anomaly)
    y = r * np.sin(true_anomaly)

    return x, y, true_anomaly

def calculate_mars_real_position(semimajor, eccentricity, period, days, tilt):
    """Calculate the 3D position of Mars in its orbit with tilt."""
    marsplane_x, marsplane_y = calculate_orbit_position(semimajor, eccentricity, period, days)[0], calculate_orbit_position(semimajor, eccentricity, period, days)[1]
    new_tilt = tilt * np.cos((2*np.pi/687)*(days + start_date - 353))
    z = np.sin(new_tilt) * np.sqrt(np.power(marsplane_x, 2) + np.power(marsplane_y, 2))
    x = np.sqrt(np.power(marsplane_x, 2) + np.power(marsplane_y, 2)) * np.cos(calculate_orbit_position(semimajor, eccentricity, period, days)[2])
    y = np.sqrt(np.power(marsplane_x, 2) + np.power(marsplane_y, 2)) * np.sin(calculate_orbit_position(semimajor, eccentricity, period, days)[2])
    return x, y, z

def gravitational_force(mass1, mass2, pos1, pos2):
    """Calculate the gravitational force between two masses."""
    # by mass 2 on mass 1, so vector points from mass 1 to mass 2, format of what force of mass 1 on mass 2, so how mass 2 moves to mass 1
    displacement_vector = np.array(pos2) - np.array(pos1)
    displacement_unit = displacement_vector / np.linalg.norm(displacement_vector)
    x,y,z = (-G * mass1 * mass2 / np.float_power(np.linalg.norm(displacement_vector),2)) * displacement_unit
    return x, y, z

def calculate_earth_lagrange_points(mass1, mass2, semimajor):
    """Calculate the Lagrange points of two masses."""
    # based on approximations thru research + derivation of effective potential gradient equal to 0
    mu = mass2 / (mass1 + mass2)
    L1 = semimajor * (1 - np.float_power(mu/3, 1/3))
    L2 = semimajor * (1 + (mu / 3)**(1/3))
    L3 = -semimajor * (1 + (5 * mu / 12))
    L4_x = semimajor * (0.5 - mu)
    L4_y = semimajor * (np.sqrt(3) / 2)
    L5_x = semimajor * (0.5 - mu)
    L5_y = -semimajor * (np.sqrt(3) / 2)
    return (L1, 0), (L2, 0), (L3, 0), (L4_x, L4_y), (L5_x, L5_y)

# iterating the rocket move equation
rocket_x = []
rocket_y = []
rocket_z = []
earth_x_arr = []
earth_y_arr = []
earth_z_arr = []
mars_x_arr = []
mars_y_arr = []
mars_z_arr = []
tangent_arr_x = []
tangent_arr_y = []
tangent_arr_z = []
normal_arr_x = []
normal_arr_y = []
normal_arr_z = []
binormal_arr_x = []
binormal_arr_y = []
binormal_arr_z = []
fig = plt.figure()
ax = fig.add_subplot(111, projection = '3d')

for j in range(start_date, days + start_date, 1):
    earth_x, earth_y = calculate_orbit_position(earth_semimajor, earth_eccentricity, earth_period, j)[0], calculate_orbit_position(earth_semimajor, earth_eccentricity, earth_period, j)[1]
    mars_x, mars_y, mars_z = calculate_mars_real_position(mars_semimajor, mars_eccentricity, mars_period, j, mars_tilt)
    earth_x_arr.append(earth_x)
    earth_y_arr.append(earth_y)
    earth_z_arr.append(0)
    mars_x_arr.append(mars_x)
    mars_y_arr.append(mars_y)
    mars_z_arr.append(mars_z)

    if j == start_date:
        rocket_pos = np.array([earth_x + 200, earth_y, 0])
        rocket_velocity_vector = np.array([rocket_velocity * np.cos(np.radians(rocket_angle)) * np.cos(np.radians(rocket_inclination)),
                                           rocket_velocity * np.sin(np.radians(rocket_angle)) * np.cos(np.radians(rocket_inclination)),
                                           rocket_velocity * np.sin(np.radians(rocket_inclination))])
    else:
        rocket_pos += rocket_velocity_vector
        force_sun = gravitational_force(sun_mass, rocket_mass, [0,0,0], rocket_pos)
        force_earth = gravitational_force(earth_mass, rocket_mass, [earth_x, earth_y, 0], rocket_pos)
        force_mars = gravitational_force(earth_mass, rocket_mass, [mars_x, mars_y, mars_z], rocket_pos)
        total_force = np.array(force_sun) + np.array(force_earth) + np.array(force_mars)
        acceleration = total_force / rocket_mass
        rocket_velocity_vector += acceleration
        tangent = rocket_velocity_vector / np.linalg.norm(rocket_velocity_vector)
        #dT = -np.gradient(tangent, axis=0)
        #normal = dT / np.linalg.norm(dT) these two don't work b/c gradient not same as regular differentiation
        normal = acceleration/ np.linalg.norm(acceleration)
        binormal = np.cross(tangent, normal) / np.linalg.norm(np.cross(tangent, normal))

    rocket_x.append(rocket_pos[0])
    rocket_y.append(rocket_pos[1])
    rocket_z.append(rocket_pos[2])
    if(j!=start_date):
        tangent_arr_x.append(tangent[0])
        tangent_arr_y.append(tangent[1])
        tangent_arr_z.append(tangent[2])
        normal_arr_x.append(normal[0])
        normal_arr_y.append(normal[1])
        normal_arr_z.append(normal[2])
        binormal_arr_x.append(binormal[0])
        binormal_arr_y.append(binormal[1])
        binormal_arr_z.append(binormal[2])
    #ax.plot(rocket_x, rocket_y, rocket_z, 'k-', label='Rocket Path' if j == days - 1 else "") # static plot of rocket path


# graphing the rocket move
earth_x, earth_y = calculate_orbit_position(earth_semimajor, earth_eccentricity, earth_period, days)[0], calculate_orbit_position(earth_semimajor, earth_eccentricity, earth_period, days)[1]
mars_x, mars_y, mars_z = calculate_mars_real_position(mars_semimajor, mars_eccentricity, mars_period, days, mars_tilt)

ax.plot(0,0,0,'yo')
ax.plot(mars_x, mars_y, mars_z, 'ro', label ='Mars Position at End')
ax.plot(earth_x, earth_y, 0, 'bo', label ='Earth Position at End')

ax.set_xlabel('X (km)')
ax.set_ylabel('Y (km)')
ax.set_zlabel('Z (km)')
ax.set_zlim(-10**8, 10**8)

line1, = ax.plot([], [], [], lw=2, label = 'Rocket Path')
line2, = ax.plot([], [], [], 'b-', lw=1, label = 'Earth Orbit')
line3, = ax.plot([], [], [], 'r-', lw=1, label = 'Mars Orbit')

#legit just to get it on the legend
#tangent_dummy, = ax.plot([], [], [], color='g', label='Tangent')
#normal_dummy, = ax.plot([], [], [], color='b', label='Normal')
#binormal_dummy = ax.plot([], [], [], color='r', label='Binormal')

ax.legend(fontsize = 'small', markerscale = 0.7, borderpad = 0.5)


quiver_t = None
quiver_n = None
quiver_b = None

def init():
    line1.set_data([], [])
    line1.set_3d_properties([])
    
    line2.set_data([], [])
    line2.set_3d_properties([])
    line3.set_data([], [])
    line3.set_3d_properties([])
    return line1, line2, line3,


def update(frame):
    global quiver_t, quiver_n, quiver_b
    max_frame = min(len(rocket_x), len(tangent_arr_x), len(normal_arr_x), len(binormal_arr_x))
    # Frame bounds check
    if frame >= max_frame or frame < 0:
        return line1, line2, line3

    line1.set_data(rocket_x[:frame], rocket_y[:frame])
    line1.set_3d_properties(rocket_z[:frame])
    line2.set_data(earth_x_arr[:frame], earth_y_arr[:frame])
    line2.set_3d_properties(earth_z_arr[:frame])
    line3.set_data(mars_x_arr[:frame], mars_y_arr[:frame])
    line3.set_3d_properties(mars_z_arr[:frame])
    px, py, pz = rocket_x[frame], rocket_y[frame], rocket_z[frame]

    # Remove previous quivers if they exist
    if hasattr(update, 'quiver_t') and update.quiver_t:
        update.quiver_t.remove()
    if hasattr(update, 'quiver_n') and update.quiver_n:
        update.quiver_n.remove()
    if hasattr(update, 'quiver_b') and update.quiver_b:
        update.quiver_b.remove()

    update.quiver_t = None
    update.quiver_n = None
    update.quiver_b = None

    if frame > 0:
        update.quiver_t = ax.quiver(px, py, pz, tangent_arr_x[frame-1], tangent_arr_y[frame-1], tangent_arr_z[frame-1], length=5e7, color='g', normalize=True)
        update.quiver_n = ax.quiver(px, py, pz, normal_arr_x[frame-1], normal_arr_y[frame-1], normal_arr_z[frame-1], length=5e7, color='b', normalize=True)
        update.quiver_b = ax.quiver(px, py, pz, binormal_arr_x[frame-1], binormal_arr_y[frame-1], binormal_arr_z[frame-1], length=5e7, color='r', normalize=True)

    return line1, line2, line3

ani = FuncAnimation(fig, update, frames=days+start_date, init_func=init, blit=True, interval=50)
ani.save('rocket_trajectory2_3d.gif', writer='pillow', fps=30)
plt.show()

