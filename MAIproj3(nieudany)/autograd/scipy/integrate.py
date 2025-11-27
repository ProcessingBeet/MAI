import scipy.integrate

import autograd.numpy as np
from autograd import make_vjp 
from autograd.builtins import tuple # lepsza tupla
from autograd.extend import defvjp_argnums, primitive # pozwala na zlecenie jak liczyc pochodna samemu
from autograd.misc import flatten # flatten i zwraca też unflatten, czyli tak jak byly wczesniej

odeint = primitive(scipy.integrate.odeint) # to jest solver - czarna skrzynka


def grad_odeint(yt, func, y0, t, func_args, **kwargs): 
    #ta funkcja definiuje pochodną względem rozwiązania zrobionego przez zczarna skrzynke odeint
    #func opisuje układ ODE, musi byc postaci func(y, t, *args) returns dy/dt
    #np func moze byc siecia neuronowa func(y, t, W, b) returns np.dot(W, y) + b
    #y0 to stan poczatkowy, wejscie dla sieci neuronowej.
    #func_args to argumenty do funkcji func, czyli np. wczesniej wspomniane W i b
    #kwargs to dodatkowe argumenty do odeint, np. atol, rtol, etc.
    #yt to rozwiazanie układu ODE, czyli y(t0), y(t1), y(t2), ..., y(tn), przy czym ostatni punkt jest dla nas najistotniejszy, bo będziemy robili mapowanie z wejscia do wyniku.
    
    T, D = np.shape(yt)
    flat_args, unflatten = flatten(func_args)

    def flat_func(y, t, flat_args):
        return func(y, t, *unflatten(flat_args))
    
    #DO FUNKCJI func muszą być przekazywane argumenty w postaci listy, ale nie wiem czy przypadkiem nie spłaszczy mi argumentów jak dam na przykład macierz.

    def unpack(x):
        #      y,      vjp_y,      vjp_t,    vjp_args
        return x[0:D], x[D : 2 * D], x[2 * D], x[2 * D + 1 :]

    def augmented_dynamics(augmented_state, t, flat_args):
        # Orginal system augmented with vjp_y, vjp_t and vjp_args.
        y, vjp_y, _, _ = unpack(augmented_state)
        vjp_all, dy_dt = make_vjp(flat_func, argnum=(0, 1, 2))(y, t, flat_args)
        vjp_y, vjp_t, vjp_args = vjp_all(-vjp_y)
        return np.hstack((dy_dt, vjp_y, vjp_t, vjp_args))

    def vjp_all(g): #bierze gradient z ostatniego punktu i liczy pochodne wsteczne
        vjp_y = g[-1, :]
        vjp_t0 = 0
        time_vjp_list = []
        vjp_args = np.zeros(np.size(flat_args))

        for i in range(T - 1, 0, -1):
            # Compute effect of moving measurement time.
            vjp_cur_t = np.dot(func(yt[i, :], t[i], *func_args), g[i, :])
            time_vjp_list.append(vjp_cur_t)
            vjp_t0 = vjp_t0 - vjp_cur_t

            # Run augmented system backwards to the previous observation.
            aug_y0 = np.hstack((yt[i, :], vjp_y, vjp_t0, vjp_args))
            aug_ans = odeint(
                augmented_dynamics, aug_y0, np.array([t[i], t[i - 1]]), tuple((flat_args,)), **kwargs
            )
            _, vjp_y, vjp_t0, vjp_args = unpack(aug_ans[1])

            # Add gradient from current output.
            vjp_y = vjp_y + g[i - 1, :]

        time_vjp_list.append(vjp_t0)
        vjp_times = np.hstack(time_vjp_list)[::-1]

        return None, vjp_y, vjp_times, unflatten(vjp_args)

    return vjp_all


def argnums_unpack(all_vjp_builder):
    # A generic autograd helper function.  Takes a function that
    # builds vjps for all arguments, and wraps it to return only required vjps.
    def build_selected_vjps(argnums, ans, combined_args, kwargs):
        vjp_func = all_vjp_builder(ans, *combined_args, **kwargs)

        def chosen_vjps(g):  # Returns whichever vjps were asked for.
            all_vjps = vjp_func(g)
            return [all_vjps[argnum] for argnum in argnums]

        return chosen_vjps

    return build_selected_vjps


defvjp_argnums(odeint, argnums_unpack(grad_odeint))
