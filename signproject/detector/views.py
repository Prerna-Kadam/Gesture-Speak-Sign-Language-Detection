import cv2
from django.http import StreamingHttpResponse
from django.shortcuts import render, redirect
from .ai_model import predict_frame
from django.http import JsonResponse
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required


@login_required(login_url='login')
def index(request):
    return render(request, 'index.html')


def base(request):
    return render(request, 'base.html')


#detect page secure karne ke liye use kiya hai
@login_required(login_url='login')
def detect(request):
    return render(request, 'detect.html')


latest_prediction = "No Sign"

def gen_frames():
    global latest_prediction
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        text = predict_frame(frame)
        latest_prediction = text   # 🔥 store latest

        cv2.putText(frame, text, (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        
@login_required(login_url='login')
def video_feed(request):
    return StreamingHttpResponse(gen_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame')

def get_prediction(request):
    global latest_prediction
    return JsonResponse({'prediction': latest_prediction})



def predict(request):
    return HttpResponse("Prediction API Working")



# Authentication system
#register

def register(request):
    if request.method == 'POST':
        username = request.POST['username']
        email = request.POST['email']
        password = request.POST['password']
        confirm_password = request.POST['confirm_password']

        if password != confirm_password:
            messages.error(request, "Passwords do not match")
            return redirect('register')

        if User.objects.filter(username=username).exists():
            messages.error(request, "Username already exists")
            return redirect('register')

        if User.objects.filter(email=email).exists():
            messages.error(request, "Email already exists")
            return redirect('register')
        

        if "@" not in email:
            messages.error(request,"Invalid email address")
            return redirect('register')
        

        if len(password) < 6:
            messages.error(request,"Password must be 6 characters")
            return redirect('register')

        user = User.objects.create_user(username=username, email=email, password=password)
        user.save()

        messages.success(request, "Account created successfully")
        return redirect('login')

    return render(request, 'register.html')


#login
def login_view(request):
    if request.method == 'POST':
        username = request.POST['username']
        password = request.POST['password']

        user = authenticate(request, username=username, password=password)

        if user is not None:
            login(request, user)
            return redirect('index')
        else:
            messages.error(request, "Invalid username or password")

    return render(request, 'login.html')



#logout
def logout_view(request):
    logout(request)
    return redirect('login')







