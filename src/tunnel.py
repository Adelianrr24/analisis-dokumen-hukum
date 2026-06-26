from pyngrok import ngrok

ngrok.set_auth_token("3DV0w1v4CnIGMN7258OvteevIjt_67DrhoPYS6ZijBy85fvLh")

public_url = ngrok.connect(8080)
print(public_url)